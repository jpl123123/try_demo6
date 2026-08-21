# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Decode-stage real drop — port of SqueezeAttention's "streaming with real drop".

Original (``LlamaModel_squeeze.forward`` decode branch):

    recent = sliding_windows[layer] - start_size
    past = cat([past[:, :, 0:start_size], past[:, :, -recent:]])

i.e. keep the ``start_size`` sink tokens plus the last ``recent`` tokens.

vLLM translation: the same selection at *block* granularity on the request's
block-table row.  ``window`` is the effective global window (mean of the
calibrated per-layer windows); the drop keeps
``start_size + max(0, window - start_size)`` tokens.
"""

from __future__ import annotations

from squeezeattention_ascend.core.blocks import (
    num_blocks_for_tokens,
    streaming_llm_block_ids,
)


def decode_recent(window: int, start_size: int) -> int:
    """``recent`` tokens kept at the tail during decode."""
    return max(0, window - start_size)


def drop_block_ids(
    block_ids: list[int],
    block_size: int,
    window: int,
    start_size: int,
) -> list[int]:
    """Keep sink blocks + recent blocks (StreamingLLM-style real drop)."""
    if not block_ids:
        return []
    recent = decode_recent(window, start_size)
    kept = streaming_llm_block_ids(block_ids, block_size, start_size, recent)
    # The current decode step still needs the last block.
    if not kept and block_ids:
        kept = [block_ids[-1]]
    return kept


def kept_tokens_after_drop(window: int, start_size: int, block_size: int) -> int:
    """Token count after a drop at block granularity.

    Matches ``drop_block_ids``: sink and recent are rounded to blocks
    separately, so the count can exceed ``window`` by up to one block.
    """
    recent = decode_recent(window, start_size)
    sink_blocks = num_blocks_for_tokens(start_size, block_size)
    recent_blocks = num_blocks_for_tokens(recent, block_size)
    return (sink_blocks + recent_blocks) * block_size
