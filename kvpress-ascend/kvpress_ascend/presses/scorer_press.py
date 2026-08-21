# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Score-based press: the vllm translation of ``kvpress.presses.scorer_press``.

Original: ``compression_ratio`` + ``score(...) -> (bsz, kv_heads, seq_len)``,
keep the ``topk(n_kept)`` tokens and gather keys/values.

vllm translation: the press scores tokens (or blocks) and keeps the
highest-scored blocks, with an optional protected sink prefix (SnapKV /
StreamingLLM style).  Because the block table is shared by all layers, the
selection is block-granular; per-token scores are aggregated per block.
"""

from __future__ import annotations

from typing import Sequence

from kvpress_ascend.core.block_selection import (
    align_kept_tokens,
    block_scores_from_token_scores,
    keep_count_from_ratio,
    num_blocks_for_tokens,
    topk_block_ids,
)
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult


class ScorerPress(BasePress):
    """Base class for score-based presses.

    Parameters
    ----------
    compression_ratio : float
        Fraction of key-value tokens to remove during compression.
    protect_tokens : int
        Number of leading tokens that are never pruned (sink/observation
        window).  Defaults to 0.
    block_reduce : str
        How to aggregate per-token scores into per-block scores: ``max`` or
        ``mean``.
    """

    name: str = "ScorerPress"

    def __init__(
        self,
        compression_ratio: float = 0.0,
        protect_tokens: int = 0,
        block_reduce: str = "max",
    ):
        assert 0 <= compression_ratio < 1, "compression_ratio must be in [0, 1)"
        self.compression_ratio = compression_ratio
        self.protect_tokens = protect_tokens
        self.block_reduce = block_reduce

    def core_params(self) -> str:
        return (
            f"ratio={self.compression_ratio:.3f} protect_tokens={self.protect_tokens} "
            f"block_reduce={self.block_reduce}"
        )

    # -- hooks for subclasses -------------------------------------------------
    def score(self, p: PressInput) -> list[float] | None:
        """Per-token importance scores; ``None`` means "no signal".

        Subclasses implement this.  ``None`` makes :meth:`compress` fall back
        to a protected-prefix + suffix keep (StreamingLLM behaviour).
        """
        raise NotImplementedError

    def n_kept_tokens(self, p: PressInput) -> int:
        return keep_count_from_ratio(p.total_tokens, self.compression_ratio)

    # -- core -----------------------------------------------------------------
    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if self.compression_ratio == 0 or not p.block_ids:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "ratio_zero_or_empty"},
            )

        n_kept = self.n_kept_tokens(p)
        n_kept = max(self.protect_tokens, n_kept)
        n_kept = min(n_kept, p.total_tokens)
        kept_tokens = align_kept_tokens(n_kept, p.block_size, pad=True)
        n_kept_blocks = num_blocks_for_tokens(kept_tokens, p.block_size)

        protect_blocks = num_blocks_for_tokens(self.protect_tokens, p.block_size)
        scores = self.score(p)

        if scores is None:
            # No scoring signal: keep sink prefix + tail (streaming style).
            kept = list(p.block_ids[:n_kept_blocks])
            stats = {"scored": False, "kept_blocks": len(kept), "freed_blocks": len(p.block_ids) - len(kept)}
        else:
            block_scores = block_scores_from_token_scores(
                scores,
                p.block_size,
                reduce=self.block_reduce,
                num_tokens=p.total_tokens,
            )
            # Pad block scores if the signal covers fewer blocks than we have.
            while len(block_scores) < len(p.block_ids):
                block_scores.append(0.0)
            block_scores = block_scores[: len(p.block_ids)]
            kept = topk_block_ids(
                p.block_ids,
                block_scores,
                n_kept_blocks,
                protect_first=protect_blocks,
            )
            stats = {
                "scored": True,
                "kept_blocks": len(kept),
                "freed_blocks": len(p.block_ids) - len(kept),
            }

        kept_tokens_actual = len(kept) * p.block_size
        stats.update(
            {
                "n_kept_tokens": n_kept,
                "kept_tokens_actual": kept_tokens_actual,
                "total_tokens": p.total_tokens,
            }
        )
        return PressResult(kept_block_ids=kept, kept_tokens=kept_tokens_actual, stats=stats)
