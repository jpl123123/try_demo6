"""Scheduling coverage: prefill-boundary compression triggers.

Compression must fire exactly once, after the request's prefill completes
(nct >= prefill_len), never during chunked prefill, and never again for a
non-decoding press; short prompts below the gate must be skipped.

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
class TestPrefillBoundary:
    def test_no_compression_before_prefill_complete(self):
        runner, tables = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        # nct still below prefill_len → no compression, no events. The base
        # runner appended one decode block during the cached step.
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 1024)], new=[]))
        assert proxy._pending_events == []
        row = tables[0].row(0)
        assert len(row) == 129
        assert row[:128] == list(range(1, 129))

    def test_compression_fires_after_prefill_complete(self):
        runner, tables = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1
        event = proxy._pending_events[0]
        assert event["status"] == "applied"
        assert event["reason"] == "prefill"
        assert len(tables[0].row(0)) < 129

    def test_chunked_prefill_does_not_compress_midway(self):
        runner, tables = _make_runner(["r1"], [4096])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        # Chunk 1..3: nct 1000, 2000, 3000 < 4096 → no compression.
        for nct in (1000, 2000, 3000):
            proxy.execute_model(FakeSchedulerOutput(new=["r1"] if nct == 1000 else [], cached=[("r1", nct)]))
            assert proxy._pending_events == []
        # Chunk 4 completes prefill → compression fires once.
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        assert len(proxy._pending_events) == 1
        # A later decode step must NOT compress again (non-decoding press).
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4097)], new=[]))
        assert len(proxy._pending_events) == 1

    def test_min_tokens_gate_skips_short_prompts(self, monkeypatch):
        monkeypatch.setenv("KVPRESS_ASCEND_MIN_TOKENS", "1024")
        runner, tables = _make_runner(["short"], [512])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["short"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("short", 512)], new=[]))
        assert proxy._pending_events == []
        row = tables[0].row(0)
        assert len(row) == 33  # 32 prefill blocks + 1 decode block, untouched

    def test_unknown_request_ignored(self):
        runner, tables = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(cached=[("ghost", 9999)], new=[]))
        assert proxy._pending_events == []

    def test_request_registration_captures_prompt_len(self):
        runner, _tables = _make_runner(["r1"], [2048])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        state = proxy.state_store.get("r1")
        assert state is not None
        # String scheduler items carry no prompt length; the runner lookup
        # resolves it (the real vllm path resolves it from the request).
        assert proxy._prefill_len_for("r1") == 2048
