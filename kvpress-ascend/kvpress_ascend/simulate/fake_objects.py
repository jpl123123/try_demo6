# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Fake vLLM V1 objects for CPU-side simulation of kvpress-ascend.

No vllm package is needed: these classes mirror the surface used by the
integration code (``input_batch.block_table``, ``num_blocks_per_row``,
``req_id_to_index``, ``kv_cache_manager.coordinator.single_type_managers``,
``block_pool.free_blocks``) so the *real* press core, worker proxy and
scheduler event handling can be exercised end-to-end on the CPU.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class FakeBlockTable:
    """Mirror of ``vllm_ascend.worker.block_table.BlockTable``."""

    def __init__(self, block_size: int, max_num_reqs: int, max_blocks_per_req: int):
        self.block_size = block_size
        self.max_num_blocks_per_req = max_blocks_per_req
        self.block_table = _NpBuffer((max_num_reqs, max_blocks_per_req))
        self.num_blocks_per_row = np.zeros(max_num_reqs, dtype=np.int32)
        self.committed = None

    def add_row(self, block_ids: list[int], row_idx: int) -> None:
        self.num_blocks_per_row[row_idx] = 0
        self.append_row(block_ids, row_idx)

    def append_row(self, block_ids, row_idx: int) -> None:
        block_ids = list(block_ids)
        start = int(self.num_blocks_per_row[row_idx])
        self.block_table.np[row_idx, start : start + len(block_ids)] = block_ids
        self.num_blocks_per_row[row_idx] += len(block_ids)

    def clear_row(self, row_idx: int) -> None:
        n = int(self.num_blocks_per_row[row_idx])
        if n > 0:
            self.block_table.np[row_idx, :n] = 0
        self.num_blocks_per_row[row_idx] = 0

    def commit_block_table(self, num_reqs: int) -> None:
        self.committed = self.block_table.np[:num_reqs].copy()

    def row(self, row_idx: int) -> list[int]:
        return [int(v) for v in self.block_table.np[row_idx, : int(self.num_blocks_per_row[row_idx])]]


class _NpBuffer:
    def __init__(self, shape):
        self.np = np.zeros(shape, dtype=np.int32)


class FakeMultiGroupBlockTable:
    """Mirror of ``MultiGroupBlockTable`` (list of per-group tables)."""

    def __init__(self, tables: list[FakeBlockTable]):
        self.block_tables = tables

    def __getitem__(self, idx: int) -> FakeBlockTable:
        return self.block_tables[idx]


class FakeInputBatch:
    def __init__(self, block_table: FakeMultiGroupBlockTable, req_ids: list[str]):
        self.block_table = block_table
        self.req_id_to_index = {req_id: i for i, req_id in enumerate(req_ids)}


class FakeBlock:
    def __init__(self, block_id: int):
        self.block_id = block_id
        self.block_hash = f"hash-{block_id}"


class FakeBlockPool:
    def __init__(self, num_blocks: int):
        self.blocks = [FakeBlock(i) for i in range(num_blocks)]
        self.freed: list[int] = []
        self.num_gpu_blocks = num_blocks

    def free_blocks(self, blocks) -> None:
        for block in blocks:
            self.freed.append(block.block_id)

    def _maybe_evict_cached_block(self, block) -> None:
        pass


class FakeSingleTypeManager:
    def __init__(self, gid: int, block_pool: FakeBlockPool, block_size: int):
        self.gid = gid
        self.block_pool = block_pool
        self.block_size = block_size
        self.req_to_blocks: dict[str, list[FakeBlock]] = {}
        self.num_cached_block: dict[str, int] = {}


class FakeKVCacheManager:
    def __init__(self, managers: list[FakeSingleTypeManager]):
        self.coordinator = type("Coord", (), {"single_type_managers": managers})()
        self.usage = 0.5


class FakeScheduler:
    """Mirror of the scheduler surface used by the scheduler patch."""

    def __init__(self, managers: list[FakeSingleTypeManager]):
        self.kv_cache_manager = FakeKVCacheManager(managers)
        self.requests: dict[str, Any] = {}
        self.block_size = managers[0].block_size if managers else 16


class FakeRequest:
    def __init__(self, req_id: str, num_prompt_tokens: int):
        self.req_id = req_id
        self.num_prompt_tokens = num_prompt_tokens
        self.prompt_token_ids = [0] * num_prompt_tokens
        self.num_computed_tokens = 0


class FakeSchedulerOutput:
    def __init__(
        self,
        cached: list[tuple[str, int]] | None = None,
        new: list[str] | None = None,
        finished: list[str] | None = None,
    ):
        self.scheduled_cached_reqs = _Cached(cached or [])
        self.scheduled_new_reqs = new or []
        self.finished_req_ids = finished or []
        self.num_scheduled_tokens = {}
        self.total_num_scheduled_tokens = 0


class _Cached:
    def __init__(self, items: list[tuple[str, int]]):
        self.req_ids = [i[0] for i in items]
        self.num_computed_tokens = [i[1] for i in items]
        self.new_token_ids: list[list[int]] = [[] for _ in items]
