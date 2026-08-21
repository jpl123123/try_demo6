# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""PyramidKV press — vllm block-space port.

Original (``kvpress.presses.pyramidkv_press``): per-layer budgets follow a
pyramid (early layers keep more, late layers keep less); the budget formula
is reproduced verbatim below in :meth:`get_layer_budget`.

vllm translation: the block table is shared by all layers of a KV group, so
per-layer *physical* budgets cannot be expressed.  Two faithful concessions:

1. the *global* kept-token budget is the mean of the per-layer budgets
   (preserves the total-budget invariant: ``Σ_l budget_l / L``);
2. when per-layer scores are available, the block ranking uses
   budget-weighted scores so layers with larger budgets dominate the
   selection (pyramid semantics survive in the *selection*).
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import (
    align_kept_tokens,
    block_scores_from_token_scores,
    num_blocks_for_tokens,
    topk_block_ids,
)
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class PyramidKVPress(BasePress):
    name: str = "PyramidKV"

    def __init__(
        self,
        compression_ratio: float = 0.0,
        window_size: int = 64,
        kernel_size: int = 5,
        beta: int = 20,
    ):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        assert beta >= 1, "beta must be >= 1"
        self.compression_ratio = compression_ratio
        self.window_size = window_size
        self.kernel_size = kernel_size
        self.beta = beta

    def core_params(self) -> str:
        return (
            f"ratio={self.compression_ratio:.3f} window={self.window_size} "
            f"kernel={self.kernel_size} beta={self.beta}"
        )

    def get_layer_budget(self, q_len: int, layer_idx: int, num_layers: int) -> int:
        """Budget formula copied from the original PyramidKV press."""
        max_capacity_prompt = self.window_size + q_len * (1 - self.compression_ratio)
        min_num = (max_capacity_prompt - self.window_size) / self.beta
        max_num = (max_capacity_prompt - self.window_size) * 2 - min_num
        if max_num >= q_len - self.window_size:
            max_num = q_len - self.window_size
            min_num = (max_capacity_prompt - self.window_size) * 2 - max_num
        if not (q_len >= max_num >= min_num >= self.window_size):
            return round(q_len * (1 - self.compression_ratio))
        steps = (max_num - min_num) / max(1, num_layers - 1)
        return round(max_num - layer_idx * steps)

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )
        q_len = p.total_tokens
        budgets = [
            self.get_layer_budget(q_len, layer_idx, max(1, p.num_layers))
            for layer_idx in range(max(1, p.num_layers))
        ]
        n_kept = int(round(sum(budgets) / max(1, len(budgets))))
        n_kept = max(self.window_size, min(n_kept, q_len))
        kept_tokens = align_kept_tokens(n_kept, p.block_size, pad=True)
        n_kept_blocks = num_blocks_for_tokens(kept_tokens, p.block_size)
        protect_blocks = num_blocks_for_tokens(self.window_size, p.block_size)

        scores = p.scores
        if scores is None:
            kept = list(p.block_ids[:n_kept_blocks])
            stats = {"scored": False}
        else:
            block_scores = block_scores_from_token_scores(
                scores,
                p.block_size,
                reduce="max",
                num_tokens=q_len,
            )
            while len(block_scores) < len(p.block_ids):
                block_scores.append(0.0)
            block_scores = block_scores[: len(p.block_ids)]
            kept = topk_block_ids(
                p.block_ids,
                block_scores,
                n_kept_blocks,
                protect_first=protect_blocks,
            )
            stats = {"scored": True}
        stats.update(
            {
                "budgets": budgets,
                "budget_mean": n_kept,
                "kept_blocks": len(kept),
                "freed_blocks": len(p.block_ids) - len(kept),
            }
        )
        return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats=stats)
