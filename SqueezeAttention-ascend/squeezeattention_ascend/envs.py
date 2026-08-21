# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Environment configuration for the SqueezeAttention-ascend package.

Master switch is the bare ``squeeze`` variable (``export squeeze=1``), with
``SQZ_ASCEND_*`` knobs.  Core parameters mirror the original tool:

- ``SQZ_ASCEND_INI_SIZE``  : initial per-layer KV budget ratio (``--ini_size``)
- ``SQZ_ASCEND_KV_CLASS3`` : budget ratio for class-3 layers (``--KV_class3``)
- ``SQZ_ASCEND_START_SIZE``: sink tokens kept during decode (``--start_token``)
- ``SQZ_ASCEND_PERCENT``   : alias of ``KV_CLASS3`` (used by some scripts)
- ``SQZ_ASCEND_DECODE_DROP_INTERVAL`` : decode steps between real drops
"""

from __future__ import annotations

import os


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return float(raw.strip())
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    try:
        return int(raw.strip())
    except (TypeError, ValueError):
        return default


def env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


def enabled() -> bool:
    return env_bool("squeeze") or env_bool("SQZ_ASCEND_ENABLE")


def logging_enabled() -> bool:
    return env_bool("SQZ_ASCEND_LOG") or env_bool("SQZ_ASCEND_LOG_CORE")


def core_logging_enabled() -> bool:
    return env_bool("SQZ_ASCEND_LOG_CORE") or env_bool("SQZ_ASCEND_LOG")


def ini_size() -> float:
    return env_float("SQZ_ASCEND_INI_SIZE", 0.21)


def kv_class3() -> float:
    # --KV_class3 (or --percent alias) controls the class-3 budget ratio.
    value = env_float("SQZ_ASCEND_KV_CLASS3", -1.0)
    if value < 0:
        value = env_float("SQZ_ASCEND_PERCENT", 0.08)
    return value


def start_size() -> int:
    return max(0, env_int("SQZ_ASCEND_START_SIZE", 4))


def decode_drop_interval() -> int:
    return max(1, env_int("SQZ_ASCEND_DECODE_DROP_INTERVAL", 1))


def min_prompt_tokens() -> int:
    """Minimum prompt length before calibration/drop applies."""
    return max(0, env_int("SQZ_ASCEND_MIN_PROMPT_TOKENS", 256))


def kmeans_clusters() -> int:
    return max(2, env_int("SQZ_ASCEND_KMEANS_CLUSTERS", 3))


def drop_in_graph_mode() -> bool:
    """Allow decode-stage drops when prefill hooks were unavailable."""
    return env_bool("SQZ_ASCEND_DROP_IN_GRAPH_MODE", True)


def allow_spec_decode() -> bool:
    """Allow block-table drops under speculative decoding (MTP/EAGLE).

    Default ``True`` since v0.2: the effective-input override machinery
    (ported from triattention, which is verified stable with Qwen3.5-MTP on
    vllm-ascend v0.23.0) keeps positions/slot-mapping/seq_lens in the
    compacted coordinate space, and tail blocks covering in-flight draft
    slots are always retained.  Set ``SQZ_ASCEND_DISABLE_SPEC=1`` for the
    emergency kill switch (skip all drops under spec decode).
    """
    return not env_bool("SQZ_ASCEND_DISABLE_SPEC", False)


def disable_spec_decode() -> bool:
    """Emergency kill switch: skip ALL drops under MTP/EAGLE."""
    return env_bool("SQZ_ASCEND_DISABLE_SPEC", False)


class SqueezeConfig:
    def __init__(self) -> None:
        self.enabled = enabled()
        self.ini_size = ini_size()
        self.kv_class3 = kv_class3()
        self.start_size = start_size()
        self.decode_drop_interval = decode_drop_interval()
        self.min_prompt_tokens = min_prompt_tokens()
        self.kmeans_clusters = kmeans_clusters()
        self.drop_in_graph_mode = drop_in_graph_mode()
        self.allow_spec = allow_spec_decode()
        self.disable_spec = disable_spec_decode()
        self.log_core = core_logging_enabled()
        self.log_all = logging_enabled()

    def core_params(self) -> str:
        return (
            f"ini_size={self.ini_size:.3f} kv_class3={self.kv_class3:.3f} "
            f"start_size={self.start_size} interval={self.decode_drop_interval} "
            f"min_prompt={self.min_prompt_tokens} clusters={self.kmeans_clusters} "
            f"allow_spec={self.allow_spec}"
        )

    @classmethod
    def from_env(cls) -> "SqueezeConfig":
        return cls()
