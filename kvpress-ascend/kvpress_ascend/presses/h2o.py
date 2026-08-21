# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""H2O (Heavy Hitter Oracle) press — vllm block-space port.

H2O (https://arxiv.org/abs/2306.14048) keeps the tokens with the largest
accumulated attention scores ("heavy hitters") plus the most recent tokens.
The original kvpress repo models it via ``CriticalKVPress(ExpectedAttentionPress)``
(attention-pattern scoring); on Ascend the fused kernels expose no attention
weights, so we score with the hidden-state similarity proxy (or key norms)
and always protect the tail block (recent tokens), mirroring H2O's
recent-token protection.
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import (
    align_kept_tokens,
    block_scores_from_token_scores,
    num_blocks_for_tokens,
    topk_block_ids,
)
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class H2OPress(BasePress):
    name: str = "H2O"

    def __init__(self, compression_ratio: float = 0.0, recent_tokens: int = 32):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        self.compression_ratio = compression_ratio
        self.recent_tokens = recent_tokens

    def core_params(self) -> str:
        return f"ratio={self.compression_ratio:.3f} recent_tokens={self.recent_tokens}"

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )
        n_kept = int(p.total_tokens * (1 - self.compression_ratio))
        n_kept = max(n_kept, self.recent_tokens)
        n_kept = min(n_kept, p.total_tokens)
        kept_tokens = align_kept_tokens(n_kept, p.block_size, pad=True)
        n_kept_blocks = num_blocks_for_tokens(kept_tokens, p.block_size)

        # Protect the tail (recent tokens): keep the last blocks unconditionally.
        recent_blocks = num_blocks_for_tokens(self.recent_tokens, p.block_size)
        tail_kept = list(p.block_ids[-recent_blocks:]) if recent_blocks > 0 else []
        head = list(p.block_ids[: len(p.block_ids) - recent_blocks]) if recent_blocks > 0 else list(p.block_ids)

        scores = p.scores
        if scores is None:
            kept = list(p.block_ids[:n_kept_blocks])
            stats = {"scored": False}
        else:
            block_scores = block_scores_from_token_scores(
                scores,
                p.block_size,
                reduce="max",
                num_tokens=p.total_tokens,
            )
            while len(block_scores) < len(p.block_ids):
                block_scores.append(0.0)
            block_scores = block_scores[: len(p.block_ids)]
            # Rank head blocks by score, then append the protected tail.
            head_scores = block_scores[: len(head)]
            head_kept = topk_block_ids(
                head,
                head_scores,
                max(0, n_kept_blocks - len(tail_kept)),
                protect_first=0,
            )
            kept = head_kept + [b for b in tail_kept if b not in set(head_kept)]
        stats = {
            "scored": bool(scores is not None),
            "kept_blocks": len(kept),
            "freed_blocks": len(p.block_ids) - len(kept),
            "recent_blocks": recent_blocks,
        }
        return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats=stats)
