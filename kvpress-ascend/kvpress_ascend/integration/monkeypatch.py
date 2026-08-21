# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Monkeypatch installer for kvpress-ascend.

Idempotent install/uninstall of the scheduler- and worker-side patches.
Nothing in vllm / vllm-ascend source is modified; we only replace methods on
live classes and keep the originals for uninstall.
"""

from __future__ import annotations

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:  # CPU simulation without vllm
    import logging

    logger = logging.getLogger("kvpress_ascend")

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.logging_control import hook_log
from kvpress_ascend.integration.input_override import (
    install_input_override_patch,
    uninstall_input_override_patch,
)
from kvpress_ascend.integration.scheduler_patch import (
    install_scheduler_patch,
    uninstall_scheduler_patch,
)
from kvpress_ascend.integration.worker_patch import (
    install_worker_patch,
    uninstall_worker_patch,
)

_INSTALLED = False


def install_kvpress_ascend() -> bool:
    global _INSTALLED
    if _INSTALLED:
        return True
    cfg = KVPressAscendConfig.from_env()
    if not cfg.enabled:
        return False
    ok_sched = install_scheduler_patch()
    ok_worker = install_worker_patch()
    ok_input = install_input_override_patch()
    if not ok_sched and not ok_worker and not ok_input:
        logger.warning("[kvpress-ascend] neither scheduler, worker nor input patches installed")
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


def uninstall_kvpress_ascend() -> None:
    global _INSTALLED
    uninstall_scheduler_patch()
    uninstall_worker_patch()
    uninstall_input_override_patch()
    _INSTALLED = False
