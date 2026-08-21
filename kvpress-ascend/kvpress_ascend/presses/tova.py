# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""TOVA press — vllm block-space port.

Original (``kvpress.presses.tova_press``): score past tokens with the last
token's attention weights (averaged over heads); the last token itself is
always kept.

vllm translation: attention weights are unavailable from the fused kernels,
so the score is approximated by the hidden-state similarity proxy (or value
norms) and the last block is always protected (the analogue of "the last
token is not pruned").
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import (
    align_kept_tokens,
    block_scores_from_token_scores,
    num_blocks_for_tokens,
    topk_block_ids,
)
from kvpress_ascend.core.kv_readers import value_norm_scores
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class TOVAPress(BasePress):
    name: str = "TOVA"

    def __init__(self, compression_ratio: float = 0.0):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        self.compression_ratio = compression_ratio

    def core_params(self) -> str:
        return f"ratio={self.compression_ratio:.3f}"

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )
        n_kept = int(p.total_tokens * (1 - self.compression_ratio))
        n_kept = max(1, min(n_kept, p.total_tokens))
        kept_tokens = align_kept_tokens(n_kept, p.block_size, pad=True)
        n_kept_blocks = num_blocks_for_tokens(kept_tokens, p.block_size)

        scores = p.scores
        if scores is None and p.dense_values is not None:
            scores = value_norm_scores(p.dense_values)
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
            # Protect the last block (the "last token"): select the best
            # n_kept-1 blocks *excluding* the last position, then append it.
            protect_last = 1 if n_kept_blocks > 1 else 0
            head = list(p.block_ids[:-protect_last]) if protect_last else list(p.block_ids)
            head_scores = block_scores[: len(head)]
            head_kept = topk_block_ids(
                head,
                head_scores,
                max(0, n_kept_blocks - protect_last),
                protect_first=0,
            )
            kept_set = set(head_kept)
            if protect_last:
                last = p.block_ids[-1]
                if last not in kept_set:
                    kept_set.add(last)
            kept = [b for b in p.block_ids if b in kept_set]
        stats = {
            "scored": bool(scores is not None),
            "kept_blocks": len(kept),
            "freed_blocks": len(p.block_ids) - len(kept),
        }
        return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats=stats)
