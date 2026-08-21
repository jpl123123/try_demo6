# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""squeezeattention-ascend: SqueezeAttention adapted to vllm-ascend v0.23.0.

The package monkeypatches the vLLM V1 scheduler and the vllm-ascend worker so
SqueezeAttention's two-stage mechanism (KMeans layer calibration during
prefill + StreamingLLM-style per-layer budget drop during decode) runs on
vLLM's paged block-table KV cache, without touching vllm-ascend source.
"""

from squeezeattention_ascend.core.calibration import (
    calibrate_windows,
    cluster_layers,
    compute_layer_windows,
    global_window,
    layer_mean_scores,
)
from squeezeattention_ascend.core.drop import (
    decode_recent,
    drop_block_ids,
    kept_tokens_after_drop,
)
from squeezeattention_ascend.envs import SqueezeConfig

__version__ = "0.1.0"

__all__ = [
    "SqueezeConfig",
    "calibrate_windows",
    "cluster_layers",
    "compute_layer_windows",
    "global_window",
    "layer_mean_scores",
    "decode_recent",
    "drop_block_ids",
    "kept_tokens_after_drop",
    "__version__",
]
