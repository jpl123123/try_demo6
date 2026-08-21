# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""StreamingLLM press — vllm block-space port.

Original (``kvpress.presses.streaming_llm_press``): keep ``n_sink`` sink
tokens and the most recent tokens; prune a contiguous middle chunk of
``n_pruned = k_len - int(k_len * (1 - ratio))`` tokens.

vllm translation: keep the first ``n_sink`` tokens (sink blocks) plus the
most recent ``kept - sink`` tokens (tail blocks) — a pure block-table
selection, no scores required.
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import (
    num_blocks_for_tokens,
    streaming_llm_block_ids,
)
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class StreamingLLMPress(BasePress):
    name: str = "StreamingLLM"

    def __init__(self, compression_ratio: float = 0.0, n_sink: int = 4):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        self.compression_ratio = compression_ratio
        self.n_sink = n_sink

    def core_params(self) -> str:
        return f"ratio={self.compression_ratio:.3f} n_sink={self.n_sink}"

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )
        kept_tokens = int(p.total_tokens * (1 - self.compression_ratio))
        if kept_tokens <= self.n_sink:
            kept_tokens = self.n_sink
        recent_size = max(0, kept_tokens - self.n_sink)
        kept = streaming_llm_block_ids(
            p.block_ids,
            p.block_size,
            self.n_sink,
            recent_size,
        )
        # StreamingLLM must never produce an empty cache when blocks exist.
        if not kept and p.block_ids:
            kept = [p.block_ids[-1]]
        stats = {
            "kept_tokens": kept_tokens,
            "sink_blocks": num_blocks_for_tokens(self.n_sink, p.block_size),
            "kept_blocks": len(kept),
            "freed_blocks": len(p.block_ids) - len(kept),
        }
        return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats=stats)
