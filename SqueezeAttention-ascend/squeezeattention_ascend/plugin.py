# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""vLLM general-plugin entry point for SqueezeAttention-ascend.

Master switch: ``export squeeze=1`` (or ``SQZ_ASCEND_ENABLE=1``).  Per-
inference core log switch: ``SQZ_ASCEND_LOG=1`` / ``SQZ_ASCEND_LOG_CORE=1``.
"""

from __future__ import annotations

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger("squeezeattention_ascend")

from squeezeattention_ascend.envs import SqueezeConfig


def register_squeeze_ascend_backend():
    cfg = SqueezeConfig.from_env()
    if not cfg.enabled:
        logger.debug(
            "[squeeze-ascend] plugin loaded but disabled "
            "(set squeeze=1 or SQZ_ASCEND_ENABLE=1 to enable)"
        )
        return
    try:
        from squeezeattention_ascend.integration.monkeypatch import install_squeeze_ascend  # noqa: PLC0415

        install_squeeze_ascend()
    except Exception as exc:  # pragma: no cover - safety guard
        logger.error("[squeeze-ascend] plugin activation failed: %s: %s", type(exc).__name__, exc)
        raise
