"""Scheduling coverage: decode-stage compression (DecodingPress).

Interval gating, target-size enforcement, and effective-cache-length
accounting after the first compression.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.presses.decoding_press import DecodingPress
from kvpress_ascend.presses.knorm import KnormPress
from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
from kvpress_ascend.simulate.fake_objects import FakeBlockTable, FakeRequest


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
class TestDecodeInterval:
    def test_should_compress_gating(self):
        press = DecodingPress(base_press=KnormPress(), compression_interval=8, target_size=512)
        assert not press.should_compress(step=3, last_compress_step=0, cache_len=2048)
        assert press.should_compress(step=8, last_compress_step=0, cache_len=2048)
        assert not press.should_compress(step=17, last_compress_step=10, cache_len=2048)  # 7 < 8
        assert not press.should_compress(step=100, last_compress_step=0, cache_len=256)  # below target

    def test_decode_compression_compresses_to_target(self, monkeypatch):
        monkeypatch.setenv("KVPRESS_ASCEND_PRESS", "DecodingKnorm")
        monkeypatch.setenv("KVPRESS_ASCEND_TARGET_SIZE", "1024")
        monkeypatch.setenv("KVPRESS_ASCEND_INTERVAL", "1")
        runner, tables = _make_runner(["r1"], [4096])
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        # Prefill completes → first compression (target 1024 = 64 blocks).
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4096)], new=[]))
        assert len(proxy._pending_events) == 1
        first = proxy._pending_events[0]
        # Tail protection may retain one extra block covering the current
        # write position: kept ∈ [target, target + block_size).
        assert 1024 <= first["cache_len_after"] <= 1024 + 16, first["cache_len_after"]
        # Decode steps append blocks; interval=1 → drop back to target each step.
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 4097)], new=[]))
        assert len(proxy._pending_events) == 2
        second = proxy._pending_events[1]
        assert 1024 <= second["cache_len_after"] <= 1024 + 16
        assert second["reason"] == "decode_interval"

    def test_effective_cache_len_accounting(self):
        press = DecodingPress(base_press=KnormPress(), compression_interval=8, target_size=512)
        # After a compression at nct=4096 to 512 tokens, 10 more tokens computed
        # → effective length 522 → still above target → eligible after interval.
        effective = 512 + max(0, 4106 - 4096)
        assert press.should_compress(step=20, last_compress_step=0, cache_len=effective)
