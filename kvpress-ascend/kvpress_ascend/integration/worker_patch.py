# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Worker-side monkeypatches for kvpress-ascend.

The worker owns ``input_batch.block_table`` (the block tables consumed by the
attention kernels) and ``model_runner.kv_cache`` (the physical KV tensors).
Compression runs on the worker:

1. at the start of ``execute_model``, for every request whose prefill
   finished in a previous step (``num_computed_tokens >= prefill_len``) and
   that has not been compressed yet (or, for ``DecodingPress``, whenever the
   interval elapses during decode);
2. the press selects the kept physical blocks;
3. the worker rewrites the request's block-table row(s) **before** the base
   runner's ``_update_states`` appends this step's new blocks, so
   ``prepare_inputs`` commits a consistent table;
4. a picklable compression event is attached to the step output so the
   scheduler can free the removed blocks.

The proxy class mirrors ``triattention.vllm.runtime.runner.TriAttentionModelRunner``
but with kvpress semantics.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:  # CPU simulation without vllm
    import logging

    logger = logging.getLogger("kvpress_ascend")

from kvpress_ascend.core.events import attach_events, build_compression_event
from kvpress_ascend.core.kv_readers import gather_dense_keys
from kvpress_ascend.core.overrides import (
    RequestOverride,
    blocks_needed_for,
    build_request_overrides,
)
from kvpress_ascend.core.state import RequestStateStore
from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.input_override import (
    clear_active_overrides,
    set_active_overrides,
)
from kvpress_ascend.logging_control import hook_log
from kvpress_ascend.presses import build_press
from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.decoding_press import DecodingPress

_ORIG_INIT_DEVICE = {}
_ORIG_EXECUTE_MODEL = {}


# ---------------------------------------------------------------------------
# block table helpers (defensive)
# ---------------------------------------------------------------------------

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


def _detect_spec_decode(base_runner: Any) -> bool:
    """Best-effort detection of an active speculative-decoding deployment.

    Reads ``num_spec_tokens`` / ``speculative_config`` from the runner or its
    ``vllm_config``; any speculative token count > 0 arms the safety gate.
    """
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
    block_table = getattr(table, "block_table", None)
    np_table = getattr(block_table, "np", None)
    if np_table is not None:
        try:
            count = int(table.num_blocks_per_row[row_idx])
            row = np_table[row_idx]
            return [int(v) for v in row[:count]]
        except Exception:
            return []
    try:
        count = int(table.num_blocks_per_row[row_idx])
        return [int(v) for v in table.block_table[row_idx, :count]]
    except Exception:
        return []


def _rewrite_row(table: Any, row_idx: int, block_ids: list[int]) -> bool:
    """Replace the request row with ``block_ids`` and zero the tail."""
    add_row = getattr(table, "add_row", None)
    if callable(add_row):
        try:
            add_row(block_ids, row_idx)
        except Exception as exc:
            logger.warning("[kvpress-ascend] add_row failed: %s", exc)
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


# ---------------------------------------------------------------------------
# runner proxy
# ---------------------------------------------------------------------------

class KVPressModelRunner:
    """Proxy around the vLLM/Ascend model runner implementing kvpress semantics."""

    def __init__(self, base_runner: Any, config: KVPressAscendConfig):
        self._base_runner = base_runner
        self.config = config
        self.press = build_press(config.press)
        self.state_store = RequestStateStore()
        self._step = 0
        self._pending_events: list[dict[str, Any]] = []
        self._installed = False
        self._spec_decode_active = _detect_spec_decode(base_runner)
        self._spec_gate_logged = False
        try:
            self._num_spec_tokens = max(
                0, int(getattr(base_runner, "num_spec_tokens", 0) or 0)
            )
        except Exception:
            self._num_spec_tokens = 0
        setattr(base_runner, "_kvpress_ascend_proxy", self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base_runner, name)

    # -- speculative-decoding safety gate -------------------------------------

    def _spec_gate_active(self) -> bool:
        """Whether compression must be skipped for this deployment.

        Since v0.2 the effective-input override machinery (ported from
        triattention, verified stable with Qwen3.5-MTP on vllm-ascend
        v0.23.0) keeps positions/slot-mapping/seq_lens in the compacted
        coordinate space and tail blocks covering in-flight draft slots are
        always retained, so compression under MTP/EAGLE is enabled by
        default.  ``KVPRESS_ASCEND_DISABLE_SPEC=1`` is the emergency kill
        switch.
        """
        if not self._spec_decode_active:
            return False
        if not self.config.disable_spec:
            if not self._spec_gate_logged:
                self._spec_gate_logged = True
                hook_log(
                    "speculative decoding active: effective-input overrides + "
                    "tail protection engaged (kill switch: "
                    "KVPRESS_ASCEND_DISABLE_SPEC=1)"
                )
            return False
        if not self._spec_gate_logged:
            self._spec_gate_logged = True
            logger.warning(
                "[kvpress-ascend][WARN] KVPRESS_ASCEND_DISABLE_SPEC=1: "
                "compression DISABLED for speculative-decoding requests."
            )
        return True

    # -- effective-length overrides -------------------------------------------

    def _build_overrides(self, scheduler_output: Any) -> dict[int, RequestOverride]:
        """Per-row effective-length overrides for compressed requests."""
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

    def _trim_stale_new_block_ids(self, scheduler_output: Any, overrides: dict[int, RequestOverride]) -> None:
        """Cap the scheduler's stale ``new_block_ids`` for compressed requests.

        With async scheduling the scheduler allocates this step's blocks from
        its PRE-compression view (longer rows).  After the worker rewrote the
        rows, appending all of them would grow the row past the kept budget.
        We keep only the blocks needed to cover
        ``effective_before + scheduled + spec_pad`` tokens, per group.
        """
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
        cached_items = getattr(cached, "req_ids", None)
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        spec_pad = self._num_spec_tokens + 1

        for i, req_id in enumerate(req_ids):
            override = overrides.get(req_id_to_index.get(req_id, -1))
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
            trimmed = self._trim_group_new_ids(
                new_ids=new_ids,
                tables=tables,
                row_idx=row_idx,
                effective_base=override.effective_base,
                q_len=q_len,
                spec_pad=spec_pad,
            )
            new_block_ids[i] = trimmed

    @staticmethod
    def _trim_group_new_ids(
        *,
        new_ids,
        tables: list[Any],
        row_idx: int,
        effective_base: int,
        q_len: int,
        spec_pad: int,
    ):
        """Trim one request's new_block_ids (flat or per-group) to capacity."""
        if isinstance(new_ids, (list, tuple)) and new_ids and isinstance(new_ids[0], (list, tuple)):
            # Per-group payload.
            groups = list(new_ids)
            out: list[Any] = []
            for gid, group in enumerate(groups):
                if gid < len(tables):
                    limit = KVPressModelRunner._new_blocks_limit(
                        tables[gid], row_idx, effective_base, q_len, spec_pad
                    )
                    out.append(list(group)[:limit] if limit is not None else list(group))
                else:
                    out.append(list(group))
            return out
        if tables:
            limit = KVPressModelRunner._new_blocks_limit(
                tables[0], row_idx, effective_base, q_len, spec_pad
            )
            if limit is not None:
                return list(new_ids)[:limit]
        return new_ids

    @staticmethod
    def _new_blocks_limit(table: Any, row_idx: int, effective_base: int, q_len: int, spec_pad: int) -> int | None:
        block_size = _resolve_block_size(table, 0)
        if block_size <= 0:
            return None
        current = _row_block_ids(table, row_idx)
        required_blocks = blocks_needed_for(effective_base + q_len + spec_pad, block_size)
        return max(0, required_blocks - len(current))

    # -- lifecycle -----------------------------------------------------------

    def _register_new_requests(self, scheduler_output: Any) -> None:
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        for item in new_reqs or []:
            req_id = _req_id_of(item)
            if req_id is None:
                continue
            prefill_len = _prefill_len_of(item)
            state = self.state_store.ensure(req_id, prefill_len=prefill_len)
            if self.config.log_all:
                hook_log("worker new request registered req=%s prefill_len=%d", req_id, prefill_len)

    def _cleanup_finished(self, scheduler_output: Any) -> None:
        finished = getattr(scheduler_output, "finished_req_ids", None)
        self.state_store.cleanup_finished(finished)

    def _update_computed(self, scheduler_output: Any) -> None:
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is None:
            return
        req_ids = getattr(cached, "req_ids", None)
        ncts = getattr(cached, "num_computed_tokens", None)
        if not isinstance(req_ids, list) or not isinstance(ncts, list):
            return
        for req_id, nct in zip(req_ids, ncts):
            try:
                nct = int(nct)
            except Exception:
                continue
            state = self.state_store.get(str(req_id))
            if state is not None:
                state.num_computed_tokens = nct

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

    # -- compression ---------------------------------------------------------

    def _candidates(self, scheduler_output: Any) -> list[dict[str, Any]]:
        """Requests eligible for compression at the start of this step."""
        candidates: list[dict[str, Any]] = []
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
                    candidates.append({"req_id": str(req_id), "nct_before": nct})
        new_reqs = getattr(scheduler_output, "scheduled_new_reqs", None)
        for item in new_reqs or []:
            req_id = _req_id_of(item)
            if req_id is not None:
                candidates.append({"req_id": req_id, "nct_before": 0})
        return candidates

    def _run_compression(self, scheduler_output: Any) -> list[dict[str, Any]]:
        """Run presses and rewrite block tables.  Returns compression events."""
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

        for cand in self._candidates(scheduler_output):
            req_id = cand["req_id"]
            nct_before = cand["nct_before"]
            state = self.state_store.get(req_id)
            if state is None:
                continue
            prefill_len = self._prefill_len_for(req_id)
            if prefill_len <= 0:
                continue
            row_idx = req_id_to_index.get(req_id)
            if not isinstance(row_idx, int):
                continue
            prefill_done = nct_before >= prefill_len
            if not state.compressed and not prefill_done:
                continue
            if prefill_len < self.config.min_compress_tokens and not state.compressed:
                continue

            is_decoding_press = isinstance(self.press, DecodingPress)
            should_run = False
            is_first_compression = not state.compressed
            if is_first_compression:
                should_run = True
            elif is_decoding_press:
                # Effective cache length after the last compression, advanced by
                # the tokens computed since then.
                cache_len = state.cache_len_after + max(
                    0, nct_before - getattr(state, "nct_at_compress", 0)
                )
                should_run = self.press.should_compress(
                    self._step, state.last_compress_step, cache_len
                )
            if not should_run:
                continue

            groups: list[dict[str, Any]] = []
            any_blocks = False
            for gid, table in enumerate(tables):
                block_ids = _row_block_ids(table, row_idx)
                if not block_ids:
                    continue
                any_blocks = True
                block_size = _resolve_block_size(table, fallback_block_size)
                total_tokens = len(block_ids) * block_size
                dense_keys = None
                if self.press.name in {"Knorm", "SnapKV", "H2O", "PyramidKV", "TOVA"}:
                    dense_keys = self._gather_dense_keys(block_ids, block_size)
                p = PressInput(
                    req_id=req_id,
                    block_ids=block_ids,
                    block_size=block_size,
                    total_tokens=total_tokens,
                    prefill_len=prefill_len,
                    layer_idx=None,
                    num_layers=self._num_layers(),
                    scores=self._scores_for(state, total_tokens),
                    dense_keys=dense_keys,
                    dense_values=None,
                    kwargs={"nct_before": nct_before, "step": self._step},
                )
                result = self.press.compress(p)
                kept = result.kept_block_ids
                if len(kept) > len(block_ids):
                    logger.warning("[kvpress-ascend] press returned more blocks than before; truncated")
                    kept = kept[: len(block_ids)]
                # Tail protection: always keep the blocks covering the current
                # step's writes plus in-flight speculative draft slots
                # (effective positions base..base+q_len+num_spec must land in
                # a kept block, or the slot mapping would write into the
                # zeroed row tail).
                tail_protect_tokens = self._num_spec_tokens + 2
                tail_blocks = blocks_needed_for(tail_protect_tokens, block_size)
                if tail_blocks > 0:
                    tail_ids = set(block_ids[-tail_blocks:])
                    merged = [b for b in block_ids if b in set(kept) or b in tail_ids]
                    if len(merged) > len(block_ids):
                        merged = merged[: len(block_ids)]
                    kept = merged
                if len(kept) < len(block_ids):
                    _rewrite_row(table, row_idx, kept)
                    groups.append(
                        {
                            "gid": gid,
                            "block_size": block_size,
                            "block_ids_before": list(block_ids),
                            "block_ids_after": list(kept),
                        }
                    )
                    if self.config.log_all:
                        hook_log(
                            "worker compressed req=%s press=%s gid=%d blocks=%d->%d "
                            "tokens=%d->%d | %s",
                            req_id,
                            self.press.name,
                            gid,
                            len(block_ids),
                            len(kept),
                            total_tokens,
                            len(kept) * block_size,
                            self.press.core_params(),
                        )
            if not groups:
                continue
            if not any_blocks:
                continue
            state.compressed = True
            state.compression_count += 1
            state.last_compress_step = self._step
            state.nct_at_compress = nct_before
            state.cache_len_after = sum(
                len(g["block_ids_after"]) * g["block_size"] for g in groups
            )
            state.block_ids_before = {g["gid"]: g["block_ids_before"] for g in groups}
            event = build_compression_event(
                req_id=req_id,
                step=self._step,
                press_name=self.press.name,
                core_params=self.press.core_params(),
                status="applied",
                reason="prefill" if is_first_compression else "decode_interval",
                cache_len_after=state.cache_len_after,
                retained_cache_len=state.cache_len_after,
                prefill_len=prefill_len,
                scheduled_tokens=0,
                num_computed_tokens=nct_before,
                groups=groups,
                stats={"kept": state.cache_len_after},
            )
            events.append(event)
        return events

    def _gather_dense_keys(self, block_ids: list[int], block_size: int):
        kv_cache = getattr(self._base_runner, "kv_cache", None)
        if not isinstance(kv_cache, dict) or not kv_cache:
            return None
        # Any layer tensor works for norm-based scoring; prefer the last.
        layer_name = list(kv_cache.keys())[-1]
        try:
            return gather_dense_keys(kv_cache[layer_name], block_ids, block_size, device="cpu")
        except Exception:
            return None

    def _scores_for(self, state, total_tokens: int):
        """Per-token scores collected during eager prefill (hidden-similarity)."""
        if not state.layer_scores:
            return None
        try:
            # Average over the layers we have scores for, truncated to tokens.
            acc = None
            for layer_scores in state.layer_scores.values():
                vals = [float(v) for v in layer_scores[:total_tokens]]
                if acc is None:
                    acc = vals
                else:
                    acc = [a + b for a, b in zip(acc, vals)]
            if acc is None:
                return None
            return [v / len(state.layer_scores) for v in acc]
        except Exception:
            return None

    def _num_layers(self) -> int:
        model = getattr(self._base_runner, "model", None)
        layers = None
        for root in (model, getattr(model, "model", None), getattr(model, "transformer", None)):
            if root is None:
                continue
            layers = getattr(root, "layers", None)
            if layers is not None:
                break
        try:
            return len(layers)
        except Exception:
            return 1

    # -- execute_model wrapper ------------------------------------------------

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        self._register_new_requests(scheduler_output)
        self._cleanup_finished(scheduler_output)
        self._update_computed(scheduler_output)
        if self.config.enabled and self.config.press:
            try:
                events = self._run_compression(scheduler_output)
                self._pending_events.extend(events)
            except Exception as exc:  # pragma: no cover - safety guard
                logger.warning("[kvpress-ascend] compression step failed: %s", exc)
        # Effective-length overrides: keep positions/slot-mapping/seq_lens in
        # the compacted coordinate space for every compressed request in this
        # step (the MTP-safe mechanism ported from triattention).
        overrides = self._build_overrides(scheduler_output)
        if overrides:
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
        if self._pending_events:
            output, attached = attach_events(output, self._pending_events)
            if attached:
                self._pending_events = []
            elif output is not None:
                # In-process fallback: attach directly to the output.
                try:
                    setattr(output, "kvpress_ascend_events", list(self._pending_events))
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
# worker class patches
# ---------------------------------------------------------------------------

def _install_proxy(worker: Any) -> bool:
    model_runner = getattr(worker, "model_runner", None)
    if model_runner is None:
        return False
    if getattr(model_runner, "_kvpress_ascend_proxy", None) is not None:
        return True
    config = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(model_runner, config)
    # Swap the worker's reference so vllm calls the proxy.
    worker.model_runner = proxy
    if config.log_all:
        hook_log(
            "worker runner proxy installed enabled=%s press=%s | %s",
            config.enabled,
            config.press,
            config.core_params(),
        )
    return True


def _patched_init_device(self, *args, **kwargs):
    for cls in type(self).__mro__:
        if cls in _ORIG_INIT_DEVICE:
            _ORIG_INIT_DEVICE[cls](self, *args, **kwargs)
            break
    else:  # pragma: no cover - defensive
        raise RuntimeError("kvpress-ascend: original init_device not found")
    _install_proxy(self)


def _patched_execute_model(self, scheduler_output, *args, **kwargs):
    _install_proxy(self)
    for cls in type(self).__mro__:
        if cls in _ORIG_EXECUTE_MODEL:
            return _ORIG_EXECUTE_MODEL[cls](self, scheduler_output, *args, **kwargs)
    raise RuntimeError("kvpress-ascend: original execute_model not found")


def install_worker_patch() -> bool:
    """Patch vllm-ascend NPUWorker (and vllm GPU Worker fallback)."""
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
        logger.debug("[kvpress-ascend] NPUWorker not importable", exc_info=True)

    try:
        from vllm.v1.worker.gpu_worker import Worker  # noqa: PLC0415

        if Worker not in _ORIG_INIT_DEVICE:
            _ORIG_INIT_DEVICE[Worker] = Worker.init_device
            _ORIG_EXECUTE_MODEL[Worker] = Worker.execute_model
            Worker.init_device = _patched_init_device
            Worker.execute_model = _patched_execute_model
            patched = True
    except Exception:
        logger.debug("[kvpress-ascend] vLLM GPU Worker not importable", exc_info=True)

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
