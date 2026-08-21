"""Scheduling coverage: multi-group (MTP/hybrid) KV caches.

vllm-ascend runs Qwen3.5-MTP with several KV cache groups, each with its own
block size and block table. Compression must rewrite each group's row with
its own kept blocks, and the scheduler must free the removed blocks per group
using each group's block size.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.scheduler_patch import apply_compression_events
from kvpress_ascend.integration.worker_patch import KVPressModelRunner, _resolve_group_tables
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeScheduler,
    FakeSchedulerOutput,
    FakeSingleTypeManager,
)
from plugin import build_applied_event, fake_blocks, make_group_payload


def _make_multi_group_runner(group_sizes=(16, 8), req_ids=("r1",), prompt_lens=(4096,)):
    tables = [FakeBlockTable(bs, len(req_ids), 4096) for bs in group_sizes]
    runner = type("R", (), {})()
    runner.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), list(req_ids))
    runner.requests = {}
    runner.cache_config = type("CC", (), {"block_size": group_sizes[0]})()
    runner.kv_cache = {}
    runner._num_layers = 32
    runner._step = 0
    runner.model = type("M", (), {"layers": [None] * 32})()
    runner.sample_tokens = lambda *a, **k: type("Out", (), {})()
    runner.execute_model = lambda scheduler_output, intermediate_tensors=None: None
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)
    for i, plen in enumerate(prompt_lens):
        for gid, table in enumerate(tables):
            n_blocks = (plen + table.block_size - 1) // table.block_size
            table.add_row(list(range(i * 1000 + gid * 100000 + 1, i * 1000 + gid * 100000 + 1 + n_blocks)), i)
    return runner, tables


@pytest.fixture(autouse=True)
def _enable_tool(monkeypatch):
    """The worker proxy only compresses when the tool master switch is on."""
    monkeypatch.setenv("kvpress", "1")


@pytest.mark.scheduling
class TestMultiGroup:
    def test_worker_rewrites_each_group(self):
        runner, tables = _make_multi_group_runner(group_sizes=(16, 8))
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        assert len(proxy._pending_events) == 1
        event = proxy._pending_events[0]
        groups = event["groups"]
        assert len(groups) == 2
        by_gid = {g["gid"]: g for g in groups}
        assert set(by_gid) == {0, 1}
        assert by_gid[0]["block_size"] == 16
        assert by_gid[1]["block_size"] == 8
        # Each group's row was rewritten to its own kept list.
        row0 = tables[0].row(0)
        row1 = tables[1].row(0)
        assert row0 == by_gid[0]["block_ids_after"]
        assert row1 == by_gid[1]["block_ids_after"]
        assert len(row0) < len(by_gid[0]["block_ids_before"])
        assert len(row1) < len(by_gid[1]["block_ids_before"])

    def test_scheduler_frees_per_group(self):
        runner, tables = _make_multi_group_runner(group_sizes=(16, 8))
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        events = proxy._pending_events
        managers = [
            FakeSingleTypeManager(gid, FakeBlockPool(100000), tables[gid].block_size)
            for gid in range(2)
        ]
        # Seed scheduler-side rows from the pre-compression payloads.
        for event in events:
            for group in event["groups"]:
                gid = group["gid"]
                managers[gid].req_to_blocks["r1"] = fake_blocks(group["block_ids_before"])
                managers[gid].num_cached_block["r1"] = len(group["block_ids_before"])
        freed = apply_compression_events(FakeScheduler(managers), events)
        expected = sum(
            len(g["block_ids_before"]) - len(g["block_ids_after"])
            for e in events for g in e["groups"]
        )
        assert freed == expected
        assert freed > 0

    def test_group_tables_resolution(self):
        runner, tables = _make_multi_group_runner()
        resolved = _resolve_group_tables(runner.input_batch.block_table)
        assert len(resolved) == 2

    def test_event_validation_per_group(self):
        # A corrupt group payload must not free anything for that group.
        mgr = FakeSingleTypeManager(0, FakeBlockPool(1000), 16)
        mgr.req_to_blocks["r1"] = fake_blocks([1, 2, 3])
        event = build_applied_event("r1", [
            make_group_payload(0, [1, 2, 3], [1, 2]),
            {"gid": 1, "block_size": 8, "block_ids_before": [7, 8], "block_ids_after": [7]},
        ])
        # gid=1 has no manager → skipped; gid=0 frees 1 block.
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 1
