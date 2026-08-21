# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Monkeypatch installer for SqueezeAttention-ascend (idempotent)."""

from __future__ import annotations

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:
    import logging

    logger = logging.getLogger("squeezeattention_ascend")

from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.scheduler_patch import (
    install_scheduler_patch,
    uninstall_scheduler_patch,
)
from squeezeattention_ascend.integration.worker_patch import (
    install_worker_patch,
    uninstall_worker_patch,
)
from squeezeattention_ascend.logging_control import hook_log

_INSTALLED = False


def install_squeeze_ascend() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True
    cfg = SqueezeConfig.from_env()
    if not cfg.enabled:
        return False
    ok_sched = install_scheduler_patch()
    ok_worker = install_worker_patch()
    ok_input = False
    try:
        from kvpress_ascend.integration.input_override import (  # noqa: PLC0415
            install_input_override_patch,
        )

        ok_input = install_input_override_patch()
    except Exception:
        logger.warning("[squeeze-ascend] kvpress-ascend input-override patch unavailable")
    if not ok_sched and not ok_worker and not ok_input:
        logger.warning("[squeeze-ascend] neither scheduler, worker nor input patches installed")
        return False
    _INSTALLED = True
    hook_log(
        "monkeypatch install complete scheduler=%s worker=%s input_override=%s | %s",
        ok_sched,
        ok_worker,
        ok_input,
        cfg.core_params(),
    )
    return True


def uninstall_squeeze_ascend() -> None:
    global _INSTALLED
    uninstall_scheduler_patch()
    uninstall_worker_patch()
    try:
        from kvpress_ascend.integration.input_override import (  # noqa: PLC0415
            uninstall_input_override_patch,
        )

        uninstall_input_override_patch()
    except Exception:
        pass
    _INSTALLED = False
