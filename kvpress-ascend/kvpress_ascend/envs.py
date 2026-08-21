# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Environment configuration for the kvpress-ascend monkeypatch package.

All switches are environment variables.  The user-facing master switch is the
bare ``kvpress`` variable (``export kvpress=1``), with ``KVPRESS_ASCEND_*``
preferred for detailed knobs so they do not collide with other tools.
"""

from __future__ import annotations

import os


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip()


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


def enabled() -> bool:
    """Master switch: ``kvpress=1`` or ``KVPRESS_ASCEND_ENABLE=1``."""
    return env_bool("kvpress") or env_bool("KVPRESS_ASCEND_ENABLE")


def logging_enabled() -> bool:
    """Master logging switch."""
    return env_bool("KVPRESS_ASCEND_LOG") or env_bool("KVPRESS_ASCEND_LOG_CORE")


def core_logging_enabled() -> bool:
    """Per-inference core-entry + core-parameter logging (the user switch)."""
    return env_bool("KVPRESS_ASCEND_LOG_CORE") or env_bool("KVPRESS_ASCEND_LOG")


def simulate_enabled() -> bool:
    return env_bool("KVPRESS_ASCEND_SIMULATE")


def press_name() -> str:
    """Which press family to run (``KVPRESS_ASCEND_PRESS``)."""
    name = env_str("KVPRESS_ASCEND_PRESS", "SnapKV")
    return name if name else "SnapKV"


def compression_ratio() -> float:
    return env_float("KVPRESS_ASCEND_RATIO", 0.5)


def compression_interval() -> int:
    """Decode-stage compression interval (steps)."""
    return max(1, env_int("KVPRESS_ASCEND_INTERVAL", 128))


def target_size() -> int:
    """Decode-stage target cache size (tokens), 0 = disabled."""
    return max(0, env_int("KVPRESS_ASCEND_TARGET_SIZE", 0))


def start_size() -> int:
    """Sink tokens kept by streaming-style presses."""
    return max(0, env_int("KVPRESS_ASCEND_START_SIZE", 32))


def window_size() -> int:
    """SnapKV-style observation window (tokens)."""
    return max(0, env_int("KVPRESS_ASCEND_WINDOW", 32))


def hidden_buffer() -> int:
    """Max buffered hidden-state samples per layer during eager prefill."""
    return max(0, env_int("KVPRESS_ASCEND_HIDDEN_BUFFER", 4096))


def min_compress_tokens() -> int:
    """Do not compress requests shorter than this many tokens."""
    return max(0, env_int("KVPRESS_ASCEND_MIN_TOKENS", 1024))


def block_pad() -> bool:
    """Pad kept token counts up to block boundaries (safe default)."""
    return env_bool("KVPRESS_ASCEND_BLOCK_PAD", True)


def allow_spec_decode() -> bool:
    """Allow compressing requests under speculative decoding (MTP/EAGLE).

    Default ``True`` since v0.2: the effective-input override machinery
    (ported from triattention, which is verified stable with Qwen3.5-MTP on
    vllm-ascend v0.23.0) keeps positions/slot-mapping/seq_lens in the
    compacted coordinate space, and tail blocks covering in-flight draft
    slots are always retained.  Set ``KVPRESS_ASCEND_DISABLE_SPEC=1`` for the
    emergency kill switch (skip all compression under spec decode).
    """
    return not env_bool("KVPRESS_ASCEND_DISABLE_SPEC", False)


def disable_spec_decode() -> bool:
    """Emergency kill switch: skip ALL compression under MTP/EAGLE."""
    return env_bool("KVPRESS_ASCEND_DISABLE_SPEC", False)


def debug_dump_dir() -> str:
    return env_str("KVPRESS_ASCEND_DUMP_DIR", "")


class KVPressAscendConfig:
    """Snapshot of every knob, used in logs to show the effective core params."""

    def __init__(self) -> None:
        self.enabled = enabled()
        self.press = press_name()
        self.compression_ratio = compression_ratio()
        self.compression_interval = compression_interval()
        self.target_size = target_size()
        self.start_size = start_size()
        self.window_size = window_size()
        self.hidden_buffer = hidden_buffer()
        self.min_compress_tokens = min_compress_tokens()
        self.block_pad = block_pad()
        self.allow_spec = allow_spec_decode()
        self.disable_spec = disable_spec_decode()
        self.log_core = core_logging_enabled()
        self.log_all = logging_enabled()

    def core_params(self) -> str:
        return (
            f"press={self.press} ratio={self.compression_ratio:.3f} "
            f"interval={self.compression_interval} target_size={self.target_size} "
            f"start_size={self.start_size} window={self.window_size} "
            f"min_tokens={self.min_compress_tokens} block_pad={self.block_pad} "
            f"allow_spec={self.allow_spec}"
        )

    @classmethod
    def from_env(cls) -> "KVPressAscendConfig":
        return cls()
