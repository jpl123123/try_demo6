# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Scheduler-side monkeypatches for kvpress-ascend.

The scheduler lives in the engine-core process.  It owns the KV cache
manager (block pool).  Our worker-side compression events travel back with
the model-runner output; here we:

1. attach kvpress-ascend state to the scheduler in ``__init__``;
2. consume compression events in ``update_from_output`` and free the removed
   physical blocks per KV group (mirroring the triattention
   ``_apply_compression_events`` design);
3. keep ``req_to_blocks`` and ``num_cached_block`` consistent so subsequent
   allocations start from the compacted row.

All accesses are defensive (``getattr``), because upstream vllm classes
evolve between releases.
"""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - depends on environment
    from vllm.logger import logger
except Exception:  # CPU simulation without vllm
    import logging

    logger = logging.getLogger("kvpress_ascend")

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.logging_control import hook_log
from kvpress_ascend.core.events import read_events

_ORIG_INIT = None
_ORIG_UPDATE_FROM_OUTPUT = None


def _resolve_managers(scheduler: Any) -> list[Any] | None:
    """Per-group single-type KV cache managers."""
    manager = getattr(scheduler, "kv_cache_manager", None)
    if manager is None:
        return None
    coordinator = getattr(manager, "coordinator", None)
    managers = getattr(coordinator, "single_type_managers", None)
    if isinstance(managers, (list, tuple)):
        return list(managers)
    if isinstance(manager, (list, tuple)):
        return list(manager)
    return [manager]


def _free_removed_blocks(manager: Any, removed_blocks: list[Any]) -> int:
    if not removed_blocks:
        return 0
    block_pool = getattr(manager, "block_pool", None)
    if block_pool is None:
        return 0
    # Best-effort prefix-cache metadata eviction before reuse.
    for block in removed_blocks:
        block_hash = getattr(block, "block_hash", None)
        if block_hash is not None:
            maybe_evict = getattr(block_pool, "_maybe_evict_cached_block", None)
            if callable(maybe_evict):
                try:
                    maybe_evict(block)
                except Exception:
                    pass
    free_blocks = getattr(block_pool, "free_blocks", None)
    if callable(free_blocks):
        try:
            free_blocks(reversed(removed_blocks))
            return len(removed_blocks)
        except Exception as exc:  # pragma: no cover - defensive
            logger.warning("[kvpress-ascend] free_blocks failed: %s", exc)
            return 0
    return 0


def apply_compression_events(scheduler: Any, events: list[dict[str, Any]]) -> int:
    """Free removed blocks for every applied event.  Returns freed block count."""
    managers = _resolve_managers(scheduler)
    if managers is None:
        return 0
    total_freed = 0
    for event in events:
        if not isinstance(event, dict) or event.get("status") != "applied":
            continue
        req_id = event.get("req_id")
        if req_id is None:
            continue
        groups = event.get("groups")
        if not isinstance(groups, list):
            continue
        for group in groups:
            if not isinstance(group, dict):
                continue
            gid = group.get("gid")
            if not isinstance(gid, int) or gid < 0 or gid >= len(managers):
                continue
            block_ids_before = group.get("block_ids_before")
            block_ids_after = group.get("block_ids_after")
            if not isinstance(block_ids_before, list) or not isinstance(block_ids_after, list):
                continue
            # Contract validation: a worker bug (kept list longer than the
            # row, or duplicate kept ids) fails loud; an unknown id is a
            # cross-process race and degrades to a warning-skip.
            if len(block_ids_after) > len(block_ids_before):
                raise ValueError(
                    f"[kvpress-ascend] invalid reclaim req={req_id} gid={gid}: "
                    f"kept {len(block_ids_after)} blocks > before {len(block_ids_before)}"
                )
            if len(set(block_ids_after)) != len(block_ids_after):
                raise ValueError(
                    f"[kvpress-ascend] invalid reclaim req={req_id} gid={gid}: "
                    f"duplicate kept block ids"
                )
            manager = managers[gid]
            req_blocks = manager.req_to_blocks.get(req_id)
            if not req_blocks:
                continue
            original_count = len(block_ids_before)
            new_blocks_this_step = list(req_blocks[original_count:])
            old_blocks = list(req_blocks[:original_count])
            by_id = {block.block_id: block for block in old_blocks}
            missing = [b for b in block_ids_after if b not in by_id]
            if missing:
                logger.warning(
                    "[kvpress-ascend] reclaim references unknown blocks req=%s gid=%d missing=%s",
                    req_id, gid, missing[:4],
                )
                continue
            kept_old = [by_id[b] for b in block_ids_after]
            removed = [block for block in old_blocks if block.block_id not in set(block_ids_after)]
            manager.req_to_blocks[req_id] = kept_old + new_blocks_this_step
            if req_id in manager.num_cached_block:
                manager.num_cached_block[req_id] = min(
                    manager.num_cached_block[req_id],
                    len(kept_old) + len(new_blocks_this_step),
                )
            total_freed += _free_removed_blocks(manager, removed)
    return total_freed


def _patched_scheduler_init(self, *args, **kwargs) -> None:
    if _ORIG_INIT is not None:
        _ORIG_INIT(self, *args, **kwargs)
    self.kvpress_ascend_config = KVPressAscendConfig.from_env()
    self._kvpress_ascend_step = 0
    if self.kvpress_ascend_config.log_all:
        hook_log(
            "Scheduler.__init__ entered (patched) enabled=%s | %s",
            self.kvpress_ascend_config.enabled,
            self.kvpress_ascend_config.core_params(),
        )


def _patched_scheduler_update_from_output(self, scheduler_output, model_runner_output):
    if _ORIG_UPDATE_FROM_OUTPUT is None:
        raise RuntimeError("kvpress-ascend: original update_from_output missing")
    outputs = _ORIG_UPDATE_FROM_OUTPUT(self, scheduler_output, model_runner_output)
    try:
        self._kvpress_ascend_step += 1
    except AttributeError:
        self._kvpress_ascend_step = 0
    events = read_events(model_runner_output, scheduler_output)
    if not events:
        return outputs
    applied = [e for e in events if e.get("status") == "applied"]
    if self.kvpress_ascend_config.log_all:
        hook_log(
            "Scheduler.update_from_output entered (patched) step=%d events=%d applied=%d",
            self._kvpress_ascend_step,
            len(events),
            len(applied),
        )
    if applied:
        freed = apply_compression_events(self, events)
        if self.kvpress_ascend_config.log_all:
            hook_log(
                "Scheduler freed blocks step=%d freed=%d",
                self._kvpress_ascend_step,
                freed,
            )
    return outputs


def install_scheduler_patch() -> bool:
    global _ORIG_INIT, _ORIG_UPDATE_FROM_OUTPUT
    try:
        from vllm.v1.core.sched.scheduler import Scheduler  # noqa: PLC0415
    except Exception:
        logger.warning("[kvpress-ascend] could not import vllm Scheduler")
        return False
    if _ORIG_INIT is None:
        _ORIG_INIT = Scheduler.__init__
        Scheduler.__init__ = _patched_scheduler_init
    if _ORIG_UPDATE_FROM_OUTPUT is None:
        _ORIG_UPDATE_FROM_OUTPUT = Scheduler.update_from_output
        Scheduler.update_from_output = _patched_scheduler_update_from_output
    return True


def uninstall_scheduler_patch() -> None:
    global _ORIG_INIT, _ORIG_UPDATE_FROM_OUTPUT
    try:
        from vllm.v1.core.sched.scheduler import Scheduler  # noqa: PLC0415
    except Exception:
        return
    if _ORIG_INIT is not None:
        Scheduler.__init__ = _ORIG_INIT
        _ORIG_INIT = None
    if _ORIG_UPDATE_FROM_OUTPUT is not None:
        Scheduler.update_from_output = _ORIG_UPDATE_FROM_OUTPUT
        _ORIG_UPDATE_FROM_OUTPUT = None
