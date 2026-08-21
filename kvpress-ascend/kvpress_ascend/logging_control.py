# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Logging control for kvpress-ascend.

The user asked for a switch that logs, at every inference, whether the
monkeypatches entered each tool's core code and with which core parameters.
All logs carry the ``[kvpress-ascend]`` prefix so they are greppable.

The vLLM logger is used when available (inside a real vllm serve process);
the stdlib logger is used otherwise (CPU simulation).
"""

from __future__ import annotations

import logging

logger = logging.getLogger("kvpress_ascend")

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger as _vllm_logger

    if _vllm_logger is not None and not logger.handlers:
        logger.handlers = _vllm_logger.handlers
        logger.propagate = _vllm_logger.propagate
        logger.level = _vllm_logger.level
except Exception:
    if not logger.handlers:
        logging.basicConfig(level=logging.INFO)


def core_log(msg: str, *args) -> None:
    """Log that a press core function was entered (per-inference switch)."""
    logger.info("[kvpress-ascend][CORE] " + msg, *args)


def hook_log(msg: str, *args) -> None:
    """Log that a monkeypatch hook (scheduler/worker) was entered."""
    logger.info("[kvpress-ascend][HOOK] " + msg, *args)


def warn(msg: str, *args) -> None:
    logger.warning("[kvpress-ascend][WARN] " + msg, *args)


def debug(msg: str, *args) -> None:
    logger.debug("[kvpress-ascend][DEBUG] " + msg, *args)
