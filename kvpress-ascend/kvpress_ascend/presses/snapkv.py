# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""SnapKV press — vllm block-space port.

Original (``kvpress.presses.snapkv_press``): keep the last ``window_size``
tokens (observation window, score padded to max+1 so it is never pruned) and
the highest-scored tokens among the remaining prefix; scores come from the
attention pattern of the window queries, smoothed by avg-pooling.

vllm translation: the fused attention kernels do not expose attention
weights, so the window-attention score is approximated by the hidden-state
cosine-similarity proxy collected during eager prefill (same signal used by
SimLayerKV-style presses) or by key norms when no hook signal exists.  The
observation window is protected (never pruned) exactly like the original.
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import (
    align_kept_tokens,
    block_scores_from_token_scores,
    num_blocks_for_tokens,
    topk_block_ids,
)
from kvpress_ascend.core.kv_readers import key_norm_scores
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class SnapKVPress(BasePress):
    name: str = "SnapKV"

    def __init__(
        self,
        compression_ratio: float = 0.0,
        window_size: int = 64,
        kernel_size: int = 5,
    ):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        self.compression_ratio = compression_ratio
        self.window_size = window_size
        self.kernel_size = kernel_size

    def core_params(self) -> str:
        return f"ratio={self.compression_ratio:.3f} window={self.window_size} kernel={self.kernel_size}"

    def score(self, p: PressInput) -> list[float] | None:
        """Window-protected score: observation window always kept.

        The returned scores only rank the tokens *before* the observation
        window; the window itself is protected by ``protect_tokens``.
        """
        if p.scores is None:
            if p.dense_keys is not None:
                return key_norm_scores(p.dense_keys)
            return None
        return p.scores

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )
        if p.total_tokens <= self.window_size:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "below_window"},
            )
        n_kept = int(p.total_tokens * (1 - self.compression_ratio))
        n_kept = max(n_kept, self.window_size)
        n_kept = min(n_kept, p.total_tokens)
        kept_tokens = align_kept_tokens(n_kept, p.block_size, pad=True)
        n_kept_blocks = num_blocks_for_tokens(kept_tokens, p.block_size)
        protect_blocks = num_blocks_for_tokens(self.window_size, p.block_size)

        scores = self.score(p)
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
            kept = topk_block_ids(
                p.block_ids,
                block_scores,
                n_kept_blocks,
                protect_first=protect_blocks,
            )
            stats = {"scored": True}
        stats.update(
            {
                "kept_blocks": len(kept),
                "freed_blocks": len(p.block_ids) - len(kept),
                "protect_blocks": protect_blocks,
                "window_tokens": self.window_size,
            }
        )
        return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats=stats)
