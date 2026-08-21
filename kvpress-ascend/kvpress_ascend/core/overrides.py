# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Effective-length/position override math (ported from triattention).

After block-table compression the request's *logical* progress
(``num_computed_tokens``) no longer matches the *physical* KV cache length
(the kept blocks).  If vLLM's input prep keeps using the logical positions,
the new token's KV write (slot mapping ``pos // block_size``) lands beyond
the rewritten row (zeroed tail → block 0) and corrupts the sink block; the
MTP drafter then reads garbage and every draft is rejected.

The fix (the mechanism that makes triattention MTP-safe):

1. for every compressed request compute ``effective_base`` = the compacted
   cache length before the current step:
   ``cache_len_after + (scheduler_nct - nct_at_compress)``
   (constant delta between compressions);
2. rebuild the step's positions for that request as
   ``effective_base + arange(q_len)`` so RoPE and the slot mapping stay in
   the compacted coordinate space;
3. overwrite the per-request ``seq_len`` with ``effective_base + q_len``
   (clamped to the worker block-table capacity) and sync it into the Ascend
   metadata buffers (``runner.seq_lens`` / ``optimistic_seq_lens_cpu``).

This module holds the pure math only; the vLLM input-prep wrapper lives in
``kvpress_ascend.integration.input_override``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RequestOverride:
    """Effective-length override for one request row in the current step."""

    req_idx: int
    effective_base: int
    pos_delta: int


def effective_base_before_step(
    *,
    state: Any,
    scheduler_nct: int | None,
    fallback_scheduled: int = 0,
) -> int | None:
    """Compact cache length before the current step (compression-anchored).

    Stable path (triattention): ``cache_len_after + (scheduler_nct -
    nct_at_compress)``.  Returns ``None`` when the request has no compression
    anchor (never compressed → no override needed).
    """
    if state is None:
        return None
    compression_count = getattr(state, "compression_count", None)
    if not isinstance(compression_count, int) or compression_count <= 0:
        return None
    cache_len_after = getattr(state, "cache_len_after", None)
    nct_at_compress = getattr(state, "nct_at_compress", None)
    if not isinstance(cache_len_after, int) or not isinstance(nct_at_compress, int):
        return None
    if isinstance(scheduler_nct, int) and scheduler_nct >= nct_at_compress:
        return max(0, cache_len_after + (scheduler_nct - nct_at_compress))
    # No scheduler anchor (defensive): assume one step has passed.
    return max(0, cache_len_after + max(0, int(fallback_scheduled)))


def build_request_overrides(
    *,
    state_store: Any,
    scheduler_output: Any,
    req_id_to_index: dict[Any, int] | None,
) -> dict[int, RequestOverride]:
    """Build per-row overrides for every compressed request scheduled now.

    ``scheduler_nct`` is the per-request ``num_computed_tokens`` reported by
    ``scheduled_cached_reqs`` (the value ``_update_states`` will write before
    ``_prepare_inputs`` runs — i.e. the cache contents before this step).

    Returns an empty dict when nothing is compressed / nothing is scheduled.
    """
    out: dict[int, RequestOverride] = {}
    if not isinstance(req_id_to_index, dict) or not req_id_to_index:
        return out
    cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
    if cached is None:
        return out
    req_ids = getattr(cached, "req_ids", None)
    ncts = getattr(cached, "num_computed_tokens", None)
    if not isinstance(req_ids, list) or not isinstance(ncts, list):
        return out
    if len(req_ids) != len(ncts):
        return out
    state_get = getattr(state_store, "get", None)
    if not callable(state_get):
        return out
    for req_id, raw_nct in zip(req_ids, ncts):
        req_idx = req_id_to_index.get(req_id)
        if not isinstance(req_idx, int):
            continue
        try:
            scheduler_nct = int(raw_nct)
        except (TypeError, ValueError):
            scheduler_nct = None
        state = state_get(str(req_id)) if not isinstance(req_id, str) else state_get(req_id)
        base = effective_base_before_step(state=state, scheduler_nct=scheduler_nct)
        if base is None:
            continue
        absolute = scheduler_nct if scheduler_nct is not None else base
        delta = int(base - absolute)
        if delta >= 0:
            continue  # nothing compressed for this request yet
        out[int(req_idx)] = RequestOverride(
            req_idx=int(req_idx),
            effective_base=int(base),
            pos_delta=int(delta),
        )
    return out


def build_effective_slot_positions(
    *,
    positions_np: np.ndarray,
    req_indices: np.ndarray,
    overrides: dict[int, RequestOverride],
) -> np.ndarray | None:
    """Rebuild flattened token positions in the compacted coordinate space.

    For every overridden row, its tokens become
    ``effective_base + arange(row_token_count)``.  Returns ``None`` when no
    override applies (caller keeps native positions).
    """
    if positions_np.size == 0 or req_indices.size == 0 or not overrides:
        return None
    out = positions_np.copy()
    changed = False
    for req_idx, override in overrides.items():
        token_indices = np.nonzero(req_indices == int(req_idx))[0]
        if token_indices.size == 0:
            continue
        base = int(override.effective_base)
        out[token_indices] = base + np.arange(int(token_indices.size), dtype=positions_np.dtype)
        changed = True
    return out if changed else None


def effective_seq_len(base: int, scheduled_tokens: int) -> int:
    """Per-request seq_len after the override: compact base + query length."""
    return max(0, int(base) + max(0, int(scheduled_tokens)))


def clamp_seq_len_to_capacity(seq_len: int, capacity: int | None) -> int:
    """Clamp the overridden seq_len to the worker block-table capacity."""
    if capacity is None or capacity <= 0:
        return int(seq_len)
    return min(int(seq_len), int(capacity))


def blocks_needed_for(tokens: int, block_size: int) -> int:
    """Whole blocks covering ``tokens`` tokens."""
    if tokens <= 0 or block_size <= 0:
        return 0
    return (int(tokens) + int(block_size) - 1) // int(block_size)
