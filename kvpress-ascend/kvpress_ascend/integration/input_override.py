# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Effective-input override wrapper for vLLM V1 / vllm-ascend input prep.

Ported from triattention's ``input_patch_vllm_v1_backend``: after the base
``_prepare_inputs`` runs, this wrapper rewrites, for every request that was
compressed:

- the flattened **positions** to ``effective_base + arange(q_len)``
  (RoPE and KV slot mapping stay in the compacted coordinate space), then
  recomputes the **slot mapping** from those positions;
- the per-request **seq_lens** to ``effective_base + q_len`` (clamped to the
  worker block-table capacity) and syncs them into the Ascend metadata
  buffers (``runner.seq_lens`` / ``optimistic_seq_lens_cpu``).

Both the v0.23 Triton ``compute_slot_mapping(num_reqs, query_start_loc,
positions)`` path and the legacy ``compute_slot_mapping(req_indices,
positions)`` + ``commit_slot_mapping`` path are supported, mirroring the
version-tolerant accessors triattention ships.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import torch

from kvpress_ascend.core.overrides import (
    RequestOverride,
    blocks_needed_for,
    build_effective_slot_positions,
    clamp_seq_len_to_capacity,
    effective_seq_len,
)

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger("kvpress_ascend")

# ---------------------------------------------------------------------------
# active override state (module-level, consumed by the patched _prepare_inputs)
# ---------------------------------------------------------------------------

_ACTIVE_OVERRIDES: dict[int, RequestOverride] = {}
_ACTIVE_CONSUMED = False


def set_active_overrides(overrides: dict[int, RequestOverride]) -> None:
    """Arm the overrides for the next ``_prepare_inputs`` call."""
    global _ACTIVE_OVERRIDES, _ACTIVE_CONSUMED
    _ACTIVE_OVERRIDES = dict(overrides or {})
    _ACTIVE_CONSUMED = False


def clear_active_overrides() -> None:
    global _ACTIVE_OVERRIDES, _ACTIVE_CONSUMED
    _ACTIVE_OVERRIDES = {}
    _ACTIVE_CONSUMED = False


def active_overrides() -> dict[int, RequestOverride]:
    return _ACTIVE_OVERRIDES


def mark_consumed() -> None:
    global _ACTIVE_CONSUMED
    _ACTIVE_CONSUMED = True


def overrides_consumed() -> bool:
    return _ACTIVE_CONSUMED


def assert_overrides_consumed() -> None:
    if _ACTIVE_OVERRIDES and not _ACTIVE_CONSUMED:
        raise RuntimeError(
            "[kvpress-ascend] EFFECTIVE_OVERRIDES_NOT_CONSUMED: "
            "overrides were armed but the patched input prep did not observe them"
        )


# ---------------------------------------------------------------------------
# version-tolerant buffer accessors (ported from triattention)
# ---------------------------------------------------------------------------

def _runner_positions_np(runner: Any, total: int) -> np.ndarray:
    positions = getattr(runner, "positions", None)
    np_attr = getattr(positions, "np", None)
    if np_attr is not None:
        return np_attr[:total]
    positions_np_buf = getattr(runner, "_positions_np_buf", None)
    if positions_np_buf is not None:
        return positions_np_buf[:total]
    if isinstance(positions, torch.Tensor):
        return positions[:total].detach().cpu().numpy()
    raise RuntimeError("[kvpress-ascend] cannot read positions numpy view from runner")


def _runner_seq_lens_np(runner: Any) -> np.ndarray:
    seq_lens = getattr(runner, "seq_lens", None)
    np_attr = getattr(seq_lens, "np", None)
    if np_attr is not None:
        return np_attr
    optimistic = getattr(runner, "optimistic_seq_lens_cpu", None)
    if isinstance(optimistic, torch.Tensor):
        return optimistic.numpy()
    if isinstance(optimistic, np.ndarray):
        return optimistic
    if isinstance(seq_lens, torch.Tensor):
        return seq_lens.detach().cpu().numpy()
    raise RuntimeError("[kvpress-ascend] cannot read seq_lens numpy view from runner")


def _runner_device(runner: Any) -> torch.device:
    device = getattr(runner, "device", None)
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    return torch.device("npu")


def _block_table_inner_tables(block_table_obj: Any) -> list[Any]:
    inner = getattr(block_table_obj, "block_tables", None)
    if isinstance(inner, (list, tuple)) and inner:
        return list(inner)
    return [block_table_obj]


def _table_block_size(table: Any) -> int | None:
    for attr_name in ("block_size", "logical_block_size", "physical_block_size"):
        try:
            value = int(getattr(table, attr_name))
        except Exception:
            continue
        if value > 0:
            return value
    return None


def _table_row_block_count(table: Any, row_idx: int) -> int | None:
    try:
        return int(table.num_blocks_per_row[row_idx])
    except Exception:
        return None


def _effective_block_table_capacity(input_batch: Any, row: int) -> int | None:
    """Min token capacity across groups for ``row`` (the binding constraint)."""
    if input_batch is None:
        return None
    block_table_obj = getattr(input_batch, "block_table", None)
    if block_table_obj is None:
        return None
    capacities: list[int] = []
    for table in _block_table_inner_tables(block_table_obj):
        block_size = _table_block_size(table)
        if block_size is None:
            continue
        row_blocks = _table_row_block_count(table, int(row))
        if row_blocks is None:
            continue
        capacities.append(max(0, int(block_size) * int(row_blocks)))
    if capacities:
        return min(capacities)
    return None


def _validate_block_table_bounds(
    *,
    input_batch: Any,
    req_indices: np.ndarray,
    seq_lens_np: np.ndarray,
    effective_positions: np.ndarray | None,
    num_reqs: int,
    validate_seq_lens: bool,
) -> None:
    """Fail loud when overridden positions/seq_lens exceed worker capacity."""
    if input_batch is None or num_reqs <= 0:
        return
    block_table_obj = getattr(input_batch, "block_table", None)
    if block_table_obj is None:
        return
    tables = _block_table_inner_tables(block_table_obj)
    req_indices_i64 = req_indices.astype(np.int64, copy=False)
    for row in range(num_reqs):
        row_mask = req_indices_i64 == int(row)
        if not bool(row_mask.any()):
            continue
        seq_len = int(seq_lens_np[row]) if validate_seq_lens else None
        for gid, table in enumerate(tables):
            block_size = _table_block_size(table)
            current_blocks = _table_row_block_count(table, row)
            if block_size is None or current_blocks is None:
                continue
            capacity = max(0, int(block_size) * int(current_blocks))
            if validate_seq_lens and seq_len is not None and seq_len > capacity:
                raise RuntimeError(
                    "[kvpress-ascend] BLOCK_TABLE_CAPACITY_MISMATCH: "
                    f"row={row} gid={gid} seq_len={seq_len} capacity={capacity}"
                )
            if effective_positions is not None:
                row_positions = effective_positions[row_mask]
                if row_positions.size and int(row_positions.max()) >= capacity:
                    raise RuntimeError(
                        "[kvpress-ascend] SLOT_POSITION_OOB: "
                        f"row={row} gid={gid} max_pos={int(row_positions.max())} capacity={capacity}"
                    )


def _apply_effective_slot_mapping(
    *,
    runner: Any,
    block_table: Any,
    req_indices_np: np.ndarray,
    slot_positions_np: np.ndarray,
    num_reqs: int,
    total_num_scheduled_tokens: int,
) -> bool:
    """Recompute slot mapping for the effective (compressed) positions."""
    if block_table is None:
        return False
    has_commit = callable(getattr(block_table, "commit_slot_mapping", None))
    if has_commit:
        # Legacy path: numpy compute + explicit GPU commit.
        block_table.compute_slot_mapping(req_indices_np, slot_positions_np)
        block_table.commit_slot_mapping(int(total_num_scheduled_tokens))
        return True
    # v0.23 path: GPU Triton kernel over (num_reqs, query_start_loc, positions).
    device = _runner_device(runner)
    positions_gpu = torch.as_tensor(slot_positions_np, device=device, dtype=torch.int64)
    query_start_loc = getattr(runner, "query_start_loc", None)
    qsl_gpu = getattr(query_start_loc, "gpu", None)
    if qsl_gpu is not None:
        query_start_loc_gpu = qsl_gpu[: num_reqs + 1]
    elif isinstance(query_start_loc, torch.Tensor):
        query_start_loc_gpu = query_start_loc[: num_reqs + 1]
    else:
        counts = np.bincount(
            req_indices_np.astype(np.int64, copy=False),
            minlength=int(num_reqs),
        ).astype(np.int64)
        cu = np.zeros(int(num_reqs) + 1, dtype=np.int64)
        cu[1:] = np.cumsum(counts)
        query_start_loc_gpu = torch.as_tensor(cu, device=device, dtype=torch.int64)
    block_table.compute_slot_mapping(int(num_reqs), query_start_loc_gpu, positions_gpu)
    return True


def _apply_seq_len_overrides_in_place(
    *,
    seq_lens_np: np.ndarray,
    num_computed_tokens_cpu: np.ndarray,
    num_scheduled_tokens: np.ndarray,
    overrides: dict[int, RequestOverride],
    num_reqs: int,
    input_batch: Any,
) -> bool:
    """Overwrite per-request seq_lens with the effective lengths."""
    if num_reqs <= 0 or not overrides:
        return False
    applied = False
    for req_idx, override in overrides.items():
        idx = int(req_idx)
        if idx < 0 or idx >= num_reqs:
            continue
        scheduled = 0
        try:
            scheduled = int(num_scheduled_tokens[idx])
        except Exception:
            continue
        new_seq_len = effective_seq_len(override.effective_base, scheduled)
        capacity = _effective_block_table_capacity(input_batch, idx)
        new_seq_len = clamp_seq_len_to_capacity(new_seq_len, capacity)
        seq_lens_np[idx] = new_seq_len
        applied = True
    return applied


def _sync_seq_lens_to_runner_buffers(runner: Any, seq_lens_np: np.ndarray, num_reqs: int) -> bool:
    """Mirror the effective seq_lens into buffers consumed by Ascend metadata."""
    if num_reqs <= 0:
        return False
    synced = False
    seq_lens = getattr(runner, "seq_lens", None)
    copy_to_gpu = getattr(seq_lens, "copy_to_gpu", None)
    if callable(copy_to_gpu):
        copy_to_gpu()
        synced = True
    elif isinstance(seq_lens, torch.Tensor):
        values = torch.as_tensor(seq_lens_np[:num_reqs], device=seq_lens.device, dtype=seq_lens.dtype)
        seq_lens[:num_reqs].copy_(values)
        if int(seq_lens.numel()) > num_reqs:
            seq_lens[num_reqs:].fill_(0)
        synced = True
    optimistic = getattr(runner, "optimistic_seq_lens_cpu", None)
    if isinstance(optimistic, torch.Tensor):
        optimistic[:num_reqs] = torch.as_tensor(seq_lens_np[:num_reqs], dtype=optimistic.dtype)
        if int(optimistic.numel()) > num_reqs:
            optimistic[num_reqs:].fill_(0)
        synced = True
    elif isinstance(optimistic, np.ndarray):
        optimistic[:num_reqs] = seq_lens_np[:num_reqs]
        if optimistic.size > num_reqs:
            optimistic[num_reqs:].fill(0)
        synced = True
    return synced


# ---------------------------------------------------------------------------
# the patched _prepare_inputs
# ---------------------------------------------------------------------------

def make_patched_prepare_inputs(original_prepare_inputs: Callable[..., Any]) -> Callable[..., Any]:
    def _patched_prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        out = original_prepare_inputs(self, scheduler_output, num_scheduled_tokens)
        overrides = active_overrides()
        if not overrides:
            return out
        mark_consumed()
        total_num_scheduled_tokens = int(getattr(scheduler_output, "total_num_scheduled_tokens", 0))
        input_batch = getattr(self, "input_batch", None)
        num_reqs = int(getattr(input_batch, "num_reqs", 0)) if input_batch is not None else 0
        if total_num_scheduled_tokens <= 0 or num_reqs <= 0 or input_batch is None:
            return out
        try:
            arange_np = getattr(self, "arange_np", None)
            req_indices = np.repeat(
                arange_np[:num_reqs] if arange_np is not None else np.arange(num_reqs),
                num_scheduled_tokens,
            )
            positions_np = _runner_positions_np(self, total_num_scheduled_tokens)
            seq_lens_np = _runner_seq_lens_np(self)

            slot_positions_np = build_effective_slot_positions(
                positions_np=positions_np,
                req_indices=req_indices,
                overrides=overrides,
            )
            if slot_positions_np is not None:
                _validate_block_table_bounds(
                    input_batch=input_batch,
                    req_indices=req_indices,
                    seq_lens_np=seq_lens_np,
                    effective_positions=slot_positions_np,
                    num_reqs=num_reqs,
                    validate_seq_lens=False,
                )
                _apply_effective_slot_mapping(
                    runner=self,
                    block_table=input_batch.block_table,
                    req_indices_np=req_indices,
                    slot_positions_np=slot_positions_np,
                    num_reqs=num_reqs,
                    total_num_scheduled_tokens=total_num_scheduled_tokens,
                )
            seq_applied = _apply_seq_len_overrides_in_place(
                seq_lens_np=seq_lens_np,
                num_computed_tokens_cpu=input_batch.num_computed_tokens_cpu,
                num_scheduled_tokens=num_scheduled_tokens,
                overrides=overrides,
                num_reqs=num_reqs,
                input_batch=input_batch,
            )
            if seq_applied:
                if seq_lens_np.size > num_reqs:
                    seq_lens_np[num_reqs:].fill(0)
                _sync_seq_lens_to_runner_buffers(self, seq_lens_np, num_reqs)
                _validate_block_table_bounds(
                    input_batch=input_batch,
                    req_indices=req_indices,
                    seq_lens_np=seq_lens_np,
                    effective_positions=None,
                    num_reqs=num_reqs,
                    validate_seq_lens=True,
                )
        except RuntimeError:
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning(
                "[kvpress-ascend][WARN] effective input override failed for this "
                "step (falling back to native prep): %s: %s",
                type(exc).__name__, exc,
            )
        return out

    return _patched_prepare_inputs


# ---------------------------------------------------------------------------
# installer
# ---------------------------------------------------------------------------

_ORIG_V1_PREPARE_INPUTS: Callable[..., Any] | None = None
_ORIG_ASCEND_V1_PREPARE_INPUTS: Callable[..., Any] | None = None
_INSTALLED = False


def install_input_override_patch() -> bool:
    """Wrap V1 ``_prepare_inputs`` on the GPU runner and the Ascend runner."""
    global _ORIG_V1_PREPARE_INPUTS, _ORIG_ASCEND_V1_PREPARE_INPUTS, _INSTALLED
    if _INSTALLED:
        return True
    patched = False
    try:
        import vllm.v1.worker.gpu_model_runner as gpu_model_runner_v1

        original = getattr(gpu_model_runner_v1.GPUModelRunner, "_prepare_inputs", None)
        if callable(original) and _ORIG_V1_PREPARE_INPUTS is None:
            _ORIG_V1_PREPARE_INPUTS = original
            gpu_model_runner_v1.GPUModelRunner._prepare_inputs = make_patched_prepare_inputs(original)
            patched = True
    except Exception:
        logger.debug("[kvpress-ascend] GPUModelRunner._prepare_inputs not patchable", exc_info=True)

    try:
        import vllm_ascend.worker.model_runner_v1 as ascend_model_runner_v1

        original = getattr(ascend_model_runner_v1.NPUModelRunner, "_prepare_inputs", None)
        if callable(original) and _ORIG_ASCEND_V1_PREPARE_INPUTS is None:
            _ORIG_ASCEND_V1_PREPARE_INPUTS = original
            ascend_model_runner_v1.NPUModelRunner._prepare_inputs = make_patched_prepare_inputs(original)
            patched = True
    except Exception:
        logger.debug("[kvpress-ascend] NPUModelRunner._prepare_inputs not patchable", exc_info=True)

    _INSTALLED = patched
    return patched


def uninstall_input_override_patch() -> None:
    global _ORIG_V1_PREPARE_INPUTS, _ORIG_ASCEND_V1_PREPARE_INPUTS, _INSTALLED
    try:
        import vllm.v1.worker.gpu_model_runner as gpu_model_runner_v1

        if _ORIG_V1_PREPARE_INPUTS is not None:
            gpu_model_runner_v1.GPUModelRunner._prepare_inputs = _ORIG_V1_PREPARE_INPUTS
    except Exception:
        pass
    try:
        import vllm_ascend.worker.model_runner_v1 as ascend_model_runner_v1

        if _ORIG_ASCEND_V1_PREPARE_INPUTS is not None:
            ascend_model_runner_v1.NPUModelRunner._prepare_inputs = _ORIG_ASCEND_V1_PREPARE_INPUTS
    except Exception:
        pass
    _ORIG_V1_PREPARE_INPUTS = None
    _ORIG_ASCEND_V1_PREPARE_INPUTS = None
    clear_active_overrides()
    _INSTALLED = False
