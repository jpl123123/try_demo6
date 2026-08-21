# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Block-space selection helpers.

vLLM's V1 KV cache is paged: tokens are stored in physical blocks of
``block_size`` tokens and every layer of a KV group shares the same block
table.  A press therefore cannot drop arbitrary tokens; it selects *blocks*.

These helpers translate token-level decisions (from the original kvpress
presses) into block-level decisions, and are shared by the press core and the
CPU-side simulation so both exercise identical code.
"""

from __future__ import annotations

from typing import Iterable


def num_blocks_for_tokens(num_tokens: int, block_size: int) -> int:
    if num_tokens <= 0 or block_size <= 0:
        return 0
    return (num_tokens + block_size - 1) // block_size


def align_kept_tokens(kept_tokens: int, block_size: int, pad: bool = True) -> int:
    """Round a kept-token count to a whole number of blocks.

    ``pad=True`` (safe default) rounds up so the kept cache always covers the
    requested token budget; ``pad=False`` rounds down (strictly conservative
    memory, may drop one more block than requested).
    """
    if kept_tokens <= 0:
        return 0
    blocks = num_blocks_for_tokens(kept_tokens, block_size)
    if pad:
        return blocks * block_size
    return max(0, (blocks - 1) * block_size) if kept_tokens % block_size == 0 else (blocks - 1) * block_size


def keep_count_from_ratio(total_tokens: int, compression_ratio: float) -> int:
    """Number of tokens kept after removing ``compression_ratio`` fraction."""
    if compression_ratio <= 0:
        return total_tokens
    if compression_ratio >= 1:
        return 0
    return int(total_tokens * (1.0 - compression_ratio))


def streaming_llm_block_ids(
    block_ids: list[int],
    block_size: int,
    start_size: int,
    recent_size: int,
) -> list[int]:
    """StreamingLLM-style keep: first blocks + last blocks.

    Returns the sub-list of ``block_ids`` to keep (order preserved).
    """
    if not block_ids:
        return []
    total_tokens = len(block_ids) * block_size
    sink_blocks = num_blocks_for_tokens(start_size, block_size)
    recent_blocks = num_blocks_for_tokens(recent_size, block_size)
    kept: list[int] = []
    for i, block_id in enumerate(block_ids):
        if i < sink_blocks:
            kept.append(block_id)
        elif i >= len(block_ids) - recent_blocks:
            kept.append(block_id)
    return kept


def topk_block_ids(
    block_ids: list[int],
    block_scores: Iterable[float],
    n_kept_blocks: int,
    protect_first: int = 0,
) -> list[int]:
    """Keep the ``n_kept_blocks`` blocks with the highest scores.

    The first ``protect_first`` blocks are always kept (sink tokens).
    Returns kept block ids in original order.
    """
    block_ids = list(block_ids)
    scores = list(block_scores)
    if len(block_ids) != len(scores):
        raise ValueError("block_ids and block_scores must have the same length")
    if n_kept_blocks <= 0:
        return []
    n_kept_blocks = min(n_kept_blocks, len(block_ids))
    protect_first = max(0, min(protect_first, len(block_ids)))
    if n_kept_blocks <= protect_first:
        return block_ids[:n_kept_blocks]

    protected = set(range(protect_first))
    # Rank non-protected blocks by score, keep top (n_kept - protected).
    candidates = [(i, scores[i]) for i in range(len(block_ids)) if i not in protected]
    candidates.sort(key=lambda item: (-item[1], item[0]))
    kept_positions = set(range(protect_first)) | {i for i, _ in candidates[: n_kept_blocks - protect_first]}
    return [block_ids[i] for i in range(len(block_ids)) if i in kept_positions]


def block_scores_from_token_scores(
    token_scores,
    block_size: int,
    reduce: str = "max",
    num_tokens: int | None = None,
) -> list[float]:
    """Aggregate per-token scores into per-block scores.

    ``token_scores`` may be a sequence of floats, a numpy array or a torch
    tensor.  ``num_tokens`` (optional) caps the number of scored tokens (the
    rest of the last block scores 0.0).
    """
    values = []
    for i, value in enumerate(token_scores):
        if num_tokens is not None and i >= num_tokens:
            break
        try:
            values.append(float(value))
        except (TypeError, ValueError):
            values.append(0.0)
    if not values:
        return []
    n_blocks = num_blocks_for_tokens(len(values), block_size)
    scores: list[float] = []
    for b in range(n_blocks):
        chunk = values[b * block_size : (b + 1) * block_size]
        if not chunk:
            scores.append(0.0)
        elif reduce == "mean":
            scores.append(sum(chunk) / len(chunk))
        else:
            scores.append(max(chunk))
    return scores


def kept_blocks_from_tokens(
    block_ids: list[int],
    block_size: int,
    kept_tokens: int,
) -> list[int]:
    """Truncate ``block_ids`` to the blocks covering ``kept_tokens``."""
    if kept_tokens <= 0:
        return []
    n_keep = num_blocks_for_tokens(kept_tokens, block_size)
    return list(block_ids[:n_keep])


def validate_kept_blocks(block_ids_before: list[int], block_ids_after: list[int]) -> None:
    """Sanity checks used by both worker and scheduler paths."""
    if len(block_ids_after) > len(block_ids_before):
        raise ValueError(
            f"kept block count {len(block_ids_after)} exceeds before {len(block_ids_before)}"
        )
    before_set = set(block_ids_before)
    if len(before_set) != len(block_ids_before):
        raise ValueError("block_ids_before contains duplicates")
    if len(set(block_ids_after)) != len(block_ids_after):
        raise ValueError("block_ids_after contains duplicates")
    missing = [b for b in block_ids_after if b not in before_set]
    if missing:
        raise ValueError(f"kept blocks not in before set: {missing[:8]}")
