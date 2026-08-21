# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Press registry for kvpress-ascend."""

from __future__ import annotations

from kvpress_ascend.envs import (
    compression_interval,
    compression_ratio,
    hidden_buffer,
    start_size,
    target_size,
    window_size,
)
from kvpress_ascend.presses.base_press import BasePress, PressInput, PressResult
from kvpress_ascend.presses.decoding_press import DecodingPress
from kvpress_ascend.presses.h2o import H2OPress
from kvpress_ascend.presses.knorm import KnormPress
from kvpress_ascend.presses.pyramidkv import PyramidKVPress
from kvpress_ascend.presses.scorer_press import ScorerPress
from kvpress_ascend.presses.snapkv import SnapKVPress
from kvpress_ascend.presses.streaming_llm import StreamingLLMPress
from kvpress_ascend.presses.tova import TOVAPress

PRESS_REGISTRY = {
    "SnapKV": lambda: SnapKVPress(compression_ratio=compression_ratio(), window_size=window_size()),
    "StreamingLLM": lambda: StreamingLLMPress(compression_ratio=compression_ratio(), n_sink=start_size()),
    "H2O": lambda: H2OPress(compression_ratio=compression_ratio()),
    "PyramidKV": lambda: PyramidKVPress(compression_ratio=compression_ratio(), window_size=window_size()),
    "Knorm": lambda: KnormPress(compression_ratio=compression_ratio()),
    "TOVA": lambda: TOVAPress(compression_ratio=compression_ratio()),
    "DecodingKnorm": lambda: DecodingPress(
        base_press=KnormPress(compression_ratio=compression_ratio()),
        compression_interval=compression_interval(),
        target_size=target_size(),
    ),
}


def build_press(name: str | None = None) -> BasePress:
    key = (name or "SnapKV").strip()
    if key not in PRESS_REGISTRY:
        raise ValueError(
            f"unknown kvpress-ascend press {key!r}; available: {sorted(PRESS_REGISTRY)}"
        )
    return PRESS_REGISTRY[key]()


__all__ = [
    "BasePress",
    "PressInput",
    "PressResult",
    "ScorerPress",
    "DecodingPress",
    "H2OPress",
    "KnormPress",
    "PyramidKVPress",
    "SnapKVPress",
    "StreamingLLMPress",
    "TOVAPress",
    "PRESS_REGISTRY",
    "build_press",
]
