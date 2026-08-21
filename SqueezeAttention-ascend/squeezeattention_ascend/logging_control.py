# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Logging control for SqueezeAttention-ascend.

Same contract as kvpress-ascend: a switch that logs, at every inference,
whether the patch entered the tool's core code (calibration / drop) with the
core parameters.
"""

from __future__ import annotations

import logging

logger = logging.getLogger("squeezeattention_ascend")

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
    logger.info("[squeeze-ascend][CORE] " + msg, *args)


def hook_log(msg: str, *args) -> None:
    logger.info("[squeeze-ascend][HOOK] " + msg, *args)


def warn(msg: str, *args) -> None:
    logger.warning("[squeeze-ascend][WARN] " + msg, *args)


def debug(msg: str, *args) -> None:
    logger.debug("[squeeze-ascend][DEBUG] " + msg, *args)
