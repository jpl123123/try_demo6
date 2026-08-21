# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker-side integration for SqueezeAttention-ascend.

Two stages (mirroring the original tool):

1. **Calibration** (prefill): armed hidden-similarity hooks collect per-token
   scores; when a request's prefill completes, KMeans calibration computes the
   per-layer windows (core of the original) and the request's cache is dropped
   to the effective global window immediately (the original also truncates the
   cache after prefill).
2. **Decode real drop**: every ``interval`` decode steps the request's
   block-table row is truncated to sink + recent blocks.

The drop rewrites ``input_batch.block_table`` rows and emits events so the
scheduler can free the removed blocks (identical plumbing to kvpress-ascend).
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger("squeezeattention_ascend")

from squeezeattention_ascend.core.calibration import calibrate_windows
from squeezeattention_ascend.core.drop import drop_block_ids
from squeezeattention_ascend.core.events import attach_events, build_drop_event
from squeezeattention_ascend.core.state import SqueezeStateStore
from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.layer_hooks import HiddenSimilarityScorer
from squeezeattention_ascend.logging_control import core_log, hook_log

# Effective-input override machinery is shared with kvpress-ascend (one
# authoritative implementation; both packages are installed together).
try:  # pragma: no cover - depends on environment
    from kvpress_ascend.core.overrides import (
        RequestOverride,
        blocks_needed_for,
        build_request_overrides,
    )
    from kvpress_ascend.integration.input_override import (
        clear_active_overrides,
        install_input_override_patch,
        set_active_overrides,
        uninstall_input_override_patch,
    )
except Exception:  # pragma: no cover - degraded mode
    RequestOverride = None  # type: ignore[assignment]
    blocks_needed_for = None  # type: ignore[assignment]
    build_request_overrides = None  # type: ignore[assignment]
    clear_active_overrides = None  # type: ignore[assignment]
    install_input_override_patch = None  # type: ignore[assignment]
    set_active_overrides = None  # type: ignore[assignment]
    uninstall_input_override_patch = None  # type: ignore[assignment]
    hook_log(
        "kvpress-ascend not importable: effective-input overrides disabled "
        "(install kvpress-ascend for MTP-safe drops)"
    )

_ORIG_INIT_DEVICE = {}
_ORIG_EXECUTE_MODEL = {}


def _detect_spec_decode(base_runner: Any) -> bool:
    """Best-effort detection of an active speculative-decoding deployment."""
    for holder in (base_runner, getattr(base_runner, "vllm_config", None)):
        speculative_config = getattr(holder, "speculative_config", None)
        if speculative_config is None:
            continue
        try:
            if int(getattr(speculative_config, "num_speculative_tokens", 0) or 0) > 0:
                return True
        except Exception:
            continue
    try:
        if int(getattr(base_runner, "num_spec_tokens", 0) or 0) > 0:
            return True
    except Exception:
        pass
    return False


def _resolve_group_tables(block_table_obj: Any) -> list[Any]:
    inner = getattr(block_table_obj, "block_tables", None)
    if isinstance(inner, (list, tuple)) and inner:
        return list(inner)
    return [block_table_obj]


def _row_block_ids(table: Any, row_idx: int) -> list[int]:
    np_table = getattr(getattr(table, "block_table", None), "np", None)
    if np_table is not None:
        try:
            count = int(table.num_blocks_per_row[row_idx])
            return [int(v) for v in np_table[row_idx][:count]]
        except Exception:
            return []
    return []


def _rewrite_row(table: Any, row_idx: int, block_ids: list[int]) -> bool:
    add_row = getattr(table, "add_row", None)
    if callable(add_row):
        try:
            add_row(block_ids, row_idx)
        except Exception as exc:
            logger.warning("[squeeze-ascend] add_row failed: %s", exc)
            return False
    np_table = getattr(getattr(table, "block_table", None), "np", None)
    if np_table is not None:
        try:
            np_table[row_idx, len(block_ids):] = 0
        except Exception:
            pass
    try:
        table.num_blocks_per_row[row_idx] = len(block_ids)
    except Exception:
        pass
    return True


def _resolve_block_size(table: Any, fallback: int) -> int:
    for attr in ("block_size", "logical_block_size"):
        value = getattr(table, attr, None)
        try:
            value = int(value)
        except Exception:
            continue
        if value and value > 0:
            return value
    return fallback


def _req_id_of(item: Any) -> str | None:
    if isinstance(item, str):
        return item
    req_id = getattr(item, "req_id", None)
    return str(req_id) if req_id is not None else None


def _prefill_len_of(item: Any) -> int:
    if isinstance(item, str):
        return 0
    value = getattr(item, "num_prompt_tokens", 0) or 0
    if not value:
        prompt_ids = getattr(item, "prompt_token_ids", None)
        if prompt_ids is not None:
            try:
                value = len(prompt_ids)
            except Exception:
                value = 0
    return int(value)


class SqueezeModelRunnerProxy:
    def __init__(self, base_runner: Any, config: SqueezeConfig):
        self._base_runner = base_runner
        self.config = config
        self.state_store = SqueezeStateStore()
        self._step = 0
        self._pending_events: list[dict[str, Any]] = []
        self.scorer: HiddenSimilarityScorer | None = None
        self._spec_decode_active = _detect_spec_decode(base_runner)
        self._spec_gate_logged = False
        try:
            self._num_spec_tokens = max(
                0, int(getattr(base_runner, "num_spec_tokens", 0) or 0)
            )
        except Exception:
            self._num_spec_tokens = 0
        self._install_scorer()
        setattr(base_runner, "_squeeze_ascend_proxy", self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_runner, name)

    # -- speculative-decoding safety gate -------------------------------------

    def _spec_gate_active(self) -> bool:
        """Whether drops must be skipped for this deployment.

        Since v0.2 the effective-input override machinery (ported from
        triattention, verified stable with Qwen3.5-MTP on vllm-ascend
        v0.23.0) keeps positions/slot-mapping/seq_lens in the compacted
        coordinate space and tail blocks covering in-flight draft slots are
        always retained, so drops under MTP/EAGLE are enabled by default.
        ``SQZ_ASCEND_DISABLE_SPEC=1`` is the emergency kill switch.
        """
        if not self._spec_decode_active:
            return False
        if not self.config.disable_spec:
            if not self._spec_gate_logged:
                self._spec_gate_logged = True
                hook_log(
                    "speculative decoding active: effective-input overrides + "
                    "tail protection engaged (kill switch: "
                    "SQZ_ASCEND_DISABLE_SPEC=1)"
                )
            return False
        if not self._spec_gate_logged:
            self._spec_gate_logged = True
            logger.warning(
                "[squeeze-ascend][WARN] SQZ_ASCEND_DISABLE_SPEC=1: "
                "KV drops DISABLED for speculative-decoding requests."
            )
        return True

    def _install_scorer(self) -> None:
        model = getattr(self._base_runner, "model", None)
        if model is None:
            return
        num_layers = 0
        layers = None
        for root in (model, getattr(model, "model", None), getattr(model, "transformer", None)):
            layers = getattr(root, "layers", None) if root is not None else None
            if layers is not None:
                num_layers = len(layers)
                break
        if num_layers <= 0:
            return
        scorer = HiddenSimilarityScorer(model, num_layers)
        if scorer.install():
            self.scorer = scorer
            if self.config.log_all:
                hook_log("hidden-similarity hooks installed layers=%d", num_layers)

    # -- lifecycle -----------------------------------------------------------

    def _register_new_requests(self, scheduler_output: Any) -> None:
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        for item in new_reqs or []:
            req_id = _req_id_of(item)
            if req_id is None:
                continue
            self.state_store.ensure(req_id, prefill_len=_prefill_len_of(item))

    def _cleanup_finished(self, scheduler_output: Any) -> None:
        self.state_store.cleanup_finished(getattr(scheduler_output, "finished_req_ids", None))

    def _prefill_len_for(self, req_id: str) -> int:
        state = self.state_store.get(req_id)
        if state is not None and state.prefill_len > 0:
            return state.prefill_len
        requests = getattr(self._base_runner, "requests", None)
        if isinstance(requests, dict):
            req = requests.get(req_id)
            if req is not None:
                value = getattr(req, "num_prompt_tokens", 0) or 0
                if value:
                    return int(value)
        return 0

    def _nct_before(self, scheduler_output: Any) -> dict[str, int]:
        out: dict[str, int] = {}
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None:
            req_ids = getattr(cached, "req_ids", None)
            ncts = getattr(cached, "num_computed_tokens", None)
            if isinstance(req_ids, list):
                for i, req_id in enumerate(req_ids):
                    nct = 0
                    if isinstance(ncts, list) and i < len(ncts):
                        try:
                            nct = int(ncts[i])
                        except Exception:
                            nct = 0
                    out[str(req_id)] = nct
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        for item in new_reqs or []:
            req_id = _req_id_of(item)
            if req_id is not None:
                out.setdefault(req_id, 0)
        return out

    # -- calibration + drop ---------------------------------------------------

    def _query_start_loc(self) -> list[int] | None:
        input_batch = getattr(self._base_runner, "input_batch", None)
        qsl = getattr(input_batch, "query_start_loc", None)
        if qsl is None:
            return None
        try:
            if hasattr(qsl, "tolist"):
                return [int(v) for v in qsl.tolist()]
            return [int(v) for v in qsl]
        except Exception:
            return None

    def _calibrate_and_drop(self, scheduler_output: Any) -> list[dict[str, Any]]:
        """Calibrate completed prefills and apply the first (prefill) drop."""
        events: list[dict[str, Any]] = []
        if self._spec_gate_active():
            return events
        nct_map = self._nct_before(scheduler_output)
        input_batch = getattr(self._base_runner, "input_batch", None)
        if input_batch is None:
            return events
        req_id_to_index = getattr(input_batch, "req_id_to_index", None)
        if not isinstance(req_id_to_index, dict):
            return events
        block_table_obj = getattr(input_batch, "block_table", None)
        if block_table_obj is None:
            return events
        tables = _resolve_group_tables(block_table_obj)
        fallback_block_size = 16
        cache_config = getattr(self._base_runner, "cache_config", None)
        try:
            fallback_block_size = int(getattr(cache_config, "block_size", 16)) or 16
        except Exception:
            pass

        for req_id, state in list(self.state_store.all().items()):
            if state.calibrated:
                continue
            prefill_len = self._prefill_len_for(req_id)
            if prefill_len <= 0:
                continue
            nct = nct_map.get(req_id, state.num_computed_tokens)
            if nct < prefill_len:
                continue
            row_idx = req_id_to_index.get(req_id)
            if not isinstance(row_idx, int):
                continue

            # ---- calibration (core of SqueezeAttention) ----
            num_layers = self._num_layers()
            layer_scores = [state.layer_scores.get(layer, []) for layer in range(num_layers)]
            scored_layers = sum(1 for scores in layer_scores if scores)
            result = calibrate_windows(
                layer_scores,
                num_layers=num_layers,
                ini_size=self.config.ini_size,
                percent=self.config.kv_class3,
                prompt_len=prefill_len,
                n_clusters=self.config.kmeans_clusters,
            )
            state.windows = result["windows"]
            state.global_window = result["global_window"]
            state.labels = result["labels"]
            state.calibrated = True
            state.calibration_log = (
                f"ini_size={self.config.ini_size:.3f} kv_class3={self.config.kv_class3:.3f} "
                f"start_size={self.config.start_size} global_window={state.global_window} "
                f"windows_head={result['windows'][:6]} labels_head={result['labels'][:6]} "
                f"scored_layers={scored_layers}"
            )
            core_log(
                "entered calibration req=%s prefill_len=%d | %s",
                req_id,
                prefill_len,
                state.calibration_log,
            )
            if self.config.log_all:
                hook_log(
                    "worker calibrated req=%s window=%d | %s",
                    req_id,
                    state.global_window,
                    state.calibration_log,
                )

            # ---- prefill drop to the effective global window ----
            event = self._drop_request(
                req_id=req_id,
                row_idx=row_idx,
                tables=tables,
                fallback_block_size=fallback_block_size,
                stage="prefill",
                reason="calibrated",
                nct=nct,
                prefill_len=prefill_len,
            )
            if event is not None:
                events.append(event)
        return events

    def _decode_drop(self, scheduler_output: Any) -> list[dict[str, Any]]:
        """Periodic decode-stage real drop for calibrated requests."""
        events: list[dict[str, Any]] = []
        if self._spec_gate_active():
            return events
        input_batch = getattr(self._base_runner, "input_batch", None)
        if input_batch is None:
            return events
        req_id_to_index = getattr(input_batch, "req_id_to_index", None)
        if not isinstance(req_id_to_index, dict):
            return events
        block_table_obj = getattr(input_batch, "block_table", None)
        if block_table_obj is None:
            return events
        tables = _resolve_group_tables(block_table_obj)
        fallback_block_size = 16
        cache_config = getattr(self._base_runner, "cache_config", None)
        try:
            fallback_block_size = int(getattr(cache_config, "block_size", 16)) or 16
        except Exception:
            pass
        nct_map = self._nct_before(scheduler_output)

        for req_id, state in list(self.state_store.all().items()):
            if not state.calibrated or state.global_window <= 0:
                continue
            if not self.config.drop_in_graph_mode and self.scorer is None:
                continue
            row_idx = req_id_to_index.get(req_id)
            if not isinstance(row_idx, int):
                continue
            if (self._step - state.last_drop_step) < self.config.decode_drop_interval:
                continue
            nct = nct_map.get(req_id, state.num_computed_tokens)
            event = self._drop_request(
                req_id=req_id,
                row_idx=row_idx,
                tables=tables,
                fallback_block_size=fallback_block_size,
                stage="decode",
                reason="interval",
                nct=nct,
                prefill_len=state.prefill_len,
            )
            if event is not None:
                events.append(event)
        return events

    def _drop_request(
        self,
        *,
        req_id: str,
        row_idx: int,
        tables: list[Any],
        fallback_block_size: int,
        stage: str,
        reason: str,
        nct: int,
        prefill_len: int,
    ):
        state = self.state_store.get(req_id)
        if state is None:
            return None
        groups: list[dict[str, Any]] = []
        cache_len_after = 0
        for gid, table in enumerate(tables):
            block_ids = _row_block_ids(table, row_idx)
            if not block_ids:
                continue
            block_size = _resolve_block_size(table, fallback_block_size)
            kept = drop_block_ids(
                block_ids,
                block_size,
                state.global_window,
                self.config.start_size,
            )
            if len(kept) >= len(block_ids):
                continue
            # Tail protection: always keep the blocks covering the current
            # step's writes plus in-flight speculative draft slots.
            if blocks_needed_for is not None:
                tail_protect_tokens = self._num_spec_tokens + 2
                tail_blocks = blocks_needed_for(tail_protect_tokens, block_size)
                if tail_blocks > 0:
                    tail_ids = set(block_ids[-tail_blocks:])
                    merged = [b for b in block_ids if b in set(kept) or b in tail_ids]
                    if len(merged) > len(block_ids):
                        merged = merged[: len(block_ids)]
                    kept = merged
                if len(kept) >= len(block_ids):
                    continue
            _rewrite_row(table, row_idx, kept)
            groups.append(
                {
                    "gid": gid,
                    "block_size": block_size,
                    "block_ids_before": list(block_ids),
                    "block_ids_after": list(kept),
                }
            )
            cache_len_after += len(kept) * block_size
            core_log(
                "entered drop_block_ids req=%s stage=%s gid=%d blocks=%d->%d "
                "window=%d start_size=%d | %s",
                req_id,
                stage,
                gid,
                len(block_ids),
                len(kept),
                state.global_window,
                self.config.start_size,
                self.config.core_params(),
            )
        if not groups:
            return None
        state.dropped = True
        state.drop_count += 1
        state.compression_count = state.drop_count
        state.last_drop_step = self._step
        state.nct_at_compress = max(0, int(nct))
        state.cache_len_after = cache_len_after
        return build_drop_event(
            req_id=req_id,
            step=self._step,
            status="applied",
            reason=reason,
            stage=stage,
            core_params=state.calibration_log or self.config.core_params(),
            cache_len_after=cache_len_after,
            retained_cache_len=cache_len_after,
            prefill_len=prefill_len,
            num_computed_tokens=nct,
            groups=groups,
            stats={"window": state.global_window, "drop_count": state.drop_count},
        )

    # -- effective-length overrides (shared machinery via kvpress-ascend) ----

    def _build_overrides(self, scheduler_output: Any) -> dict:
        """Per-row effective-length overrides for dropped requests."""
        if build_request_overrides is None:
            return {}
        input_batch = getattr(self._base_runner, "input_batch", None)
        if input_batch is None:
            return {}
        req_id_to_index = getattr(input_batch, "req_id_to_index", None)
        if not isinstance(req_id_to_index, dict):
            return {}
        return build_request_overrides(
            state_store=self.state_store,
            scheduler_output=scheduler_output,
            req_id_to_index=req_id_to_index,
        )

    def _trim_stale_new_block_ids(self, scheduler_output: Any, overrides: dict) -> None:
        """Cap the scheduler's stale ``new_block_ids`` for dropped requests."""
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is None:
            return
        req_ids = getattr(cached, "req_ids", None)
        new_block_ids = getattr(cached, "new_block_ids", None)
        if not isinstance(req_ids, list) or not isinstance(new_block_ids, list):
            return
        if len(req_ids) != len(new_block_ids):
            return
        input_batch = getattr(self._base_runner, "input_batch", None)
        if input_batch is None:
            return
        block_table_obj = getattr(input_batch, "block_table", None)
        if block_table_obj is None:
            return
        tables = _resolve_group_tables(block_table_obj)
        req_id_to_index = getattr(input_batch, "req_id_to_index", None)
        if not isinstance(req_id_to_index, dict):
            return
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        spec_pad = self._num_spec_tokens + 1
        for i, req_id in enumerate(req_ids):
            req_idx = req_id_to_index.get(req_id, -1)
            override = overrides.get(req_idx)
            if override is None:
                continue
            row_idx = req_id_to_index.get(req_id)
            if not isinstance(row_idx, int):
                continue
            q_len = 1
            if isinstance(scheduled, dict):
                try:
                    q_len = max(1, int(scheduled.get(req_id, 1) or 1))
                except Exception:
                    q_len = 1
            new_ids = new_block_ids[i]
            if new_ids is None:
                continue
            new_block_ids[i] = self._trim_group_new_ids(
                new_ids, tables, row_idx, override.effective_base, q_len, spec_pad
            )

    def _trim_group_new_ids(self, new_ids, tables, row_idx, effective_base, q_len, spec_pad):
        if blocks_needed_for is None:
            return new_ids
        if isinstance(new_ids, (list, tuple)) and new_ids and isinstance(new_ids[0], (list, tuple)):
            out = []
            for gid, group in enumerate(new_ids):
                if gid < len(tables):
                    limit = self._new_blocks_limit(tables[gid], row_idx, effective_base, q_len, spec_pad)
                    out.append(list(group)[:limit] if limit is not None else list(group))
                else:
                    out.append(list(group))
            return out
        if tables:
            limit = self._new_blocks_limit(tables[0], row_idx, effective_base, q_len, spec_pad)
            if limit is not None:
                return list(new_ids)[:limit]
        return new_ids

    def _new_blocks_limit(self, table, row_idx, effective_base, q_len, spec_pad):
        block_size = _resolve_block_size(table, 0)
        if block_size <= 0:
            return None
        current = _row_block_ids(table, row_idx)
        required_blocks = blocks_needed_for(effective_base + q_len + spec_pad, block_size)
        return max(0, required_blocks - len(current))

    def _num_layers(self) -> int:
        model = getattr(self._base_runner, "model", None)
        layers = None
        for root in (model, getattr(model, "model", None), getattr(model, "transformer", None)):
            layers = getattr(root, "layers", None) if root is not None else None
            if layers is not None:
                break
        try:
            return len(layers)
        except Exception:
            return 1

    # -- execute_model wrapper -------------------------------------------------

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        self._register_new_requests(scheduler_output)
        self._cleanup_finished(scheduler_output)

        # Arm hooks when this step contains prefill (new requests).
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        scorer_armed = False
        if new_reqs and self.scorer is not None:
            req_order = [r for r in (_req_id_of(item) for item in new_reqs) if r is not None]
            if req_order:
                self.scorer.arm(req_order)
                scorer_armed = True

        output = None
        overrides = self._build_overrides(scheduler_output)
        if overrides and set_active_overrides is not None:
            self._trim_stale_new_block_ids(scheduler_output, overrides)
            set_active_overrides(overrides)
            try:
                output = self._base_runner.execute_model(
                    scheduler_output=scheduler_output,
                    intermediate_tensors=intermediate_tensors,
                )
            finally:
                clear_active_overrides()
        else:
            output = self._base_runner.execute_model(
                scheduler_output=scheduler_output,
                intermediate_tensors=intermediate_tensors,
            )

        if scorer_armed:
            self.scorer.disarm()
            input_batch = getattr(self._base_runner, "input_batch", None)
            if self.scorer.slice_into(self.state_store, input_batch) and self.config.log_all:
                hook_log("worker sliced prefill similarity scores into request state")

        if self.config.enabled:
            try:
                events = self._calibrate_and_drop(scheduler_output)
                events.extend(self._decode_drop(scheduler_output))
                self._pending_events.extend(events)
            except Exception as exc:  # pragma: no cover - safety guard
                logger.warning("[squeeze-ascend] drop step failed: %s", exc)

        if self._pending_events:
            output, attached = attach_events(output, self._pending_events)
            if attached:
                self._pending_events = []
            elif output is not None:
                try:
                    setattr(output, "squeeze_ascend_events", list(self._pending_events))
                    self._pending_events = []
                except Exception:
                    pass
        return output

    def sample_tokens(self, *args, **kwargs):
        output = self._base_runner.sample_tokens(*args, **kwargs)
        if self._pending_events:
            output, attached = attach_events(output, self._pending_events)
            if attached:
                self._pending_events = []
        return output


# ---------------------------------------------------------------------------
# class-level patches (same pattern as kvpress-ascend)
# ---------------------------------------------------------------------------

def _install_proxy(worker: Any) -> bool:
    model_runner = getattr(worker, "model_runner", None)
    if model_runner is None:
        return False
    if getattr(model_runner, "_squeeze_ascend_proxy", None) is not None:
        return True
    config = SqueezeConfig.from_env()
    proxy = SqueezeModelRunnerProxy(model_runner, config)
    worker.model_runner = proxy
    if config.log_all:
        hook_log("worker runner proxy installed enabled=%s | %s", config.enabled, config.core_params())
    return True


def _patched_init_device(self, *args, **kwargs):
    for cls in type(self).__mro__:
        if cls in _ORIG_INIT_DEVICE:
            _ORIG_INIT_DEVICE[cls](self, *args, **kwargs)
            break
    else:  # pragma: no cover - defensive
        raise RuntimeError("squeeze-ascend: original init_device not found")
    _install_proxy(self)


def _patched_execute_model(self, scheduler_output, *args, **kwargs):
    _install_proxy(self)
    for cls in type(self).__mro__:
        if cls in _ORIG_EXECUTE_MODEL:
            return _ORIG_EXECUTE_MODEL[cls](self, scheduler_output, *args, **kwargs)
    raise RuntimeError("squeeze-ascend: original execute_model not found")


def install_worker_patch() -> bool:
    patched = False
    try:
        from vllm_ascend.worker.worker import NPUWorker  # noqa: PLC0415

        if NPUWorker not in _ORIG_INIT_DEVICE:
            _ORIG_INIT_DEVICE[NPUWorker] = NPUWorker.init_device
            _ORIG_EXECUTE_MODEL[NPUWorker] = NPUWorker.execute_model
            NPUWorker.init_device = _patched_init_device
            NPUWorker.execute_model = _patched_execute_model
            patched = True
    except Exception:
        logger.debug("[squeeze-ascend] NPUWorker not importable", exc_info=True)
    try:
        from vllm.v1.worker.gpu_worker import Worker  # noqa: PLC0415

        if Worker not in _ORIG_INIT_DEVICE:
            _ORIG_INIT_DEVICE[Worker] = Worker.init_device
            _ORIG_EXECUTE_MODEL[Worker] = Worker.execute_model
            Worker.init_device = _patched_init_device
            Worker.execute_model = _patched_execute_model
            patched = True
    except Exception:
        logger.debug("[squeeze-ascend] vLLM GPU Worker not importable", exc_info=True)
    if patched:
        hook_log("worker patches installed: %s", ",".join(cls.__name__ for cls in _ORIG_INIT_DEVICE))
    return patched


def uninstall_worker_patch() -> None:
    for cls, original in list(_ORIG_INIT_DEVICE.items()):
        try:
            cls.init_device = original
        except Exception:
            pass
    for cls, original in list(_ORIG_EXECUTE_MODEL.items()):
        try:
            cls.execute_model = original
        except Exception:
            pass
    _ORIG_INIT_DEVICE.clear()
    _ORIG_EXECUTE_MODEL.clear()
