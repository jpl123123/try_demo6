# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Block-level helpers (self-contained copy; no cross-package dependency)."""

from __future__ import annotations


def num_blocks_for_tokens(num_tokens: int, block_size: int) -> int:
    if num_tokens <= 0 or block_size <= 0:
        return 0
    return (num_tokens + block_size - 1) // block_size


def streaming_llm_block_ids(
    block_ids: list[int],
    block_size: int,
    start_size: int,
    recent_size: int,
) -> list[int]:
    """Keep sink blocks + tail blocks (order preserved)."""
    if not block_ids:
        return []
    sink_blocks = num_blocks_for_tokens(start_size, block_size)
    recent_blocks = num_blocks_for_tokens(recent_size, block_size)
    kept: list[int] = []
    for i, block_id in enumerate(block_ids):
        if i < sink_blocks:
            kept.append(block_id)
        elif i >= len(block_ids) - recent_blocks:
            kept.append(block_id)
    return kept


def kept_blocks_count(kept_tokens: int, block_size: int) -> int:
    return num_blocks_for_tokens(kept_tokens, block_size)
