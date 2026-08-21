# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""vLLM general-plugin entry point for kvpress-ascend.

Activated when vllm loads ``vllm.general_plugins`` entry points.  The master
switch is the bare ``kvpress`` environment variable (``export kvpress=1``) or
``KVPRESS_ASCEND_ENABLE=1``; the per-inference core log switch is
``KVPRESS_ASCEND_LOG=1`` / ``KVPRESS_ASCEND_LOG_CORE=1``.
"""

from __future__ import annotations

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger("kvpress_ascend")

from kvpress_ascend.envs import KVPressAscendConfig, enabled
from kvpress_ascend.logging_control import hook_log


def register_kvpress_ascend_backend():
    """Entry point called by vLLM's plugin manager at startup."""
    cfg = KVPressAscendConfig.from_env()
    if not cfg.enabled:
        logger.debug(
            "[kvpress-ascend] plugin loaded but disabled "
            "(set kvpress=1 or KVPRESS_ASCEND_ENABLE=1 to enable)"
        )
        return
    try:
        from kvpress_ascend.integration.monkeypatch import install_kvpress_ascend  # noqa: PLC0415

        install_kvpress_ascend()
    except Exception as exc:  # pragma: no cover - safety guard
        logger.error("[kvpress-ascend] plugin activation failed: %s: %s", type(exc).__name__, exc)
        raise
