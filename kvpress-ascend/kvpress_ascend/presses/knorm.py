# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Knorm press — vllm block-space port.

Original (``kvpress.presses.knorm_press``): ``score = -keys.norm(dim=-1)``,
keep the top-``n_kept`` keys.  Only needs the keys, which makes it the most
faithful press to port: the worker gathers the request's dense keys from the
paged KV-cache tensor (``core.kv_readers``) and scores tokens by their key
norm (higher norm = more important, matching the original sign convention).
"""

from __future__ import annotations

from kvpress_ascend.core.kv_readers import key_norm_scores
from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.scorer_press import ScorerPress


class KnormPress(ScorerPress):
    name: str = "Knorm"

    def __init__(self, compression_ratio: float = 0.0, protect_tokens: int = 0):
        super().__init__(compression_ratio=compression_ratio, protect_tokens=protect_tokens)

    def score(self, p: PressInput) -> list[float] | None:
        if p.dense_keys is None:
            return None
        norms = key_norm_scores(p.dense_keys)
        if norms is None:
            return None
        # Original signs scores as -||k|| and keeps the *largest* (least
        # negative).  Keeping the largest norm is equivalent.
        return norms
