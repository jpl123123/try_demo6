# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""DecodingPress — vllm block-space port of kvpress's decode-stage wrapper.

Original (``kvpress.presses.decoding_press``): wraps a ScorerPress, compresses
the cache every ``compression_interval`` decode steps down to ``target_size``
tokens.

vllm translation: identical semantics; the worker integration invokes the
wrapped press during decode steps when ``(step - last_compress) >= interval``
and ``cache_len > target_size``.
"""

from __future__ import annotations

from kvpress_ascend.core.block_selection import align_kept_tokens
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult
from kvpress_ascend.presses.scorer_press import ScorerPress


class DecodingPress(BasePress):
    name: str = "Decoding"

    def __init__(
        self,
        base_press: ScorerPress,
        compression_interval: int = 128,
        target_size: int = 2048,
    ):
        assert isinstance(base_press, ScorerPress), "DecodingPress requires a ScorerPress"
        self.base_press = base_press
        self.compression_interval = max(1, compression_interval)
        self.target_size = max(0, target_size)

    def core_params(self) -> str:
        return (
            f"base={self.base_press.name} interval={self.compression_interval} "
            f"target_size={self.target_size} base_ratio={self.base_press.compression_ratio:.3f}"
        )

    def should_compress(self, step: int, last_compress_step: int, cache_len: int) -> bool:
        if self.target_size <= 0:
            return False
        if cache_len <= self.target_size:
            return False
        return (step - last_compress_step) >= self.compression_interval

    def n_kept_tokens(self, cache_len: int) -> int:
        kept = min(cache_len, self.target_size)
        return kept

    def compress(self, p: PressInput) -> PressResult:
        self._log_core_entry(p)
        if not p.block_ids:
            return PressResult(kept_block_ids=[], kept_tokens=0, stats={"compressed": False})
        # Override the wrapped press's ratio with a target-size derived ratio
        # for this step, then delegate to its scorer core.
        target = min(p.total_tokens, self.target_size)
        if target >= p.total_tokens:
            return PressResult(
                kept_block_ids=list(p.block_ids),
                kept_tokens=p.total_tokens,
                stats={"compressed": False, "reason": "target_reached"},
            )
        effective_ratio = 1.0 - (target / p.total_tokens)
        # Keep the wrapped press configuration but drive its kept count.
        try:
            base = self.base_press
            saved_ratio = base.compression_ratio
            base.compression_ratio = effective_ratio
            try:
                return base.compress(p)
            finally:
                base.compression_ratio = saved_ratio
        except AttributeError:
            # Some presses do not expose a mutable ratio; fall back to a
            # plain truncation to the target.
            kept_tokens = align_kept_tokens(target, p.block_size, pad=True)
            n_blocks = (kept_tokens + p.block_size - 1) // p.block_size
            kept = list(p.block_ids[:n_blocks])
            return PressResult(kept_block_ids=kept, kept_tokens=len(kept) * p.block_size, stats={})
