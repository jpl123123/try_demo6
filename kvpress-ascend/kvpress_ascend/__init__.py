# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""kvpress-ascend: NVIDIA kvpress presses adapted to vllm-ascend v0.23.0.

The package monkeypatches the vLLM V1 scheduler (engine-core) and the
vllm-ascend worker so that kvpress-style KV cache compression presses operate
on vLLM's paged block-table KV cache, without touching vllm-ascend source.
"""

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.presses import (
    BasePress,
    DecodingPress,
    H2OPress,
    KnormPress,
    PressInput,
    PressResult,
    PyramidKVPress,
    ScorerPress,
    SnapKVPress,
    StreamingLLMPress,
    TOVAPress,
    build_press,
)

__version__ = "0.2.0"

__all__ = [
    "KVPressAscendConfig",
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
    "build_press",
    "__version__",
]
