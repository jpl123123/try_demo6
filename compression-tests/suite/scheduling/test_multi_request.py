"""Scheduling coverage: multi-request batches and request lifecycle.

Each request's compression is independent; finished requests are cleaned up;
events carry the correct per-request payloads; the row index mapping holds
across mixed new/cached steps.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner


def _make_runner(req_ids, prompt_lens, block_size=16, max_blocks=4096):
    tables = [FakeBlockTable(block_size, len(req_ids), max_blocks)]
    runner = FakeBaseRunner(tables, req_ids)
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)
    for i, plen in enumerate(prompt_lens):
        n_blocks = (plen + block_size - 1) // block_size
        tables[0].add_row(list(range(i * 1000 + 1, i * 1000 + 1 + n_blocks)), i)
    return runner, tables


@pytest.fixture(autouse=True)
def _enable_tool(monkeypatch):
    """The worker proxy only compresses when the tool master switch is on."""
    monkeypatch.setenv("kvpress", "1")


@pytest.mark.scheduling
class TestMultiRequest:
    def test_independent_compression_per_request(self):
        runner, tables = _make_runner(["a", "b"], [2048, 4096])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["a", "b"], cached=[]))
        # Only a finished prefill; b not yet.
        proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2048), ("b", 1000)], new=[]))
        assert len(proxy._pending_events) == 1
        assert proxy._pending_events[0]["req_id"] == "a"
        # Both complete → second event for b only.
        proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2049), ("b", 4096)], new=[]))
        assert len(proxy._pending_events) == 2
        assert {e["req_id"] for e in proxy._pending_events} == {"a", "b"}

    def test_finished_request_cleanup(self):
        runner, tables = _make_runner(["a"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["a"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2048)], new=[], finished=["a"]))
        assert proxy.state_store.get("a") is None

    def test_events_preserve_per_request_rows(self):
        runner, tables = _make_runner(["a", "b"], [2048, 2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["a", "b"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("a", 2048), ("b", 2048)], new=[]))
        events = {e["req_id"]: e for e in proxy._pending_events}
        assert set(events) == {"a", "b"}
        for req_id in ("a", "b"):
            before = events[req_id]["groups"][0]["block_ids_before"]
            after = events[req_id]["groups"][0]["block_ids_after"]
            assert set(after).issubset(set(before))
            # Rows are independent: a and b must not share block ids.
            other = "b" if req_id == "a" else "a"
            assert set(before).isdisjoint(set(events[other]["groups"][0]["block_ids_before"]))
