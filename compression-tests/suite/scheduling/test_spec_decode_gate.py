"""Scheduling coverage: speculative-decoding safety gate (MTP/EAGLE).

The safe default is to skip all KV compression/drops when the deployment
uses speculative decoding (the drafter cross-attends over the main KV cache
and reads the draft-group block tables; rewriting/freeing blocks at the
prefill boundary has been observed to break draft acceptance and precede an
HCCL watchdog failure).  ``KVPRESS_ASCEND_ALLOW_SPEC=1`` /
``SQZ_ASCEND_ALLOW_SPEC=1`` force-enable after an A/B run.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner, _detect_spec_decode
from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
from kvpress_ascend.simulate.fake_objects import FakeBlockTable, FakeRequest
from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
from squeezeattention_ascend.simulate.debug_runner import FakeBaseRunner as SFakeBaseRunner
from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockTable as SFakeBlockTable,
    FakeRequest as SFakeRequest,
    FakeSchedulerOutput as SFakeSchedulerOutput,
)


def _kvpress_runner(spec_tokens: int):
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    runner.requests["r1"] = FakeRequest("r1", 2048)
    tables[0].add_row(list(range(1, 129)), 0)
    if spec_tokens > 0:
        runner.num_spec_tokens = spec_tokens
        runner.speculative_config = type("SC", (), {"num_speculative_tokens": spec_tokens})()
    return runner, tables


def _squeeze_runner(spec_tokens: int):
    tables = [SFakeBlockTable(16, 1, 4096)]
    runner = SFakeBaseRunner(tables, ["r1"])
    runner.requests["r1"] = SFakeRequest("r1", 2048)
    tables[0].add_row(list(range(1, 129)), 0)
    if spec_tokens > 0:
        runner.num_spec_tokens = spec_tokens
        runner.speculative_config = type("SC", (), {"num_speculative_tokens": spec_tokens})()
    return runner, tables


@pytest.fixture(autouse=True)
def _enable_tools(monkeypatch):
    monkeypatch.setenv("kvpress", "1")
    monkeypatch.setenv("squeeze", "1")


@pytest.mark.scheduling
class TestSpecDecodeGate:
    def test_detection(self):
        runner, _ = _kvpress_runner(0)
        assert _detect_spec_decode(runner) is False
        runner, _ = _kvpress_runner(3)
        assert _detect_spec_decode(runner) is True

    def test_kvpress_enabled_by_default_under_spec(self):
        runner, tables = _kvpress_runner(3)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_decode_active is True
        # Since v0.2 the effective-input overrides make MTP compression safe;
        # the gate is open unless the kill switch is set.
        assert proxy._spec_gate_active() is False
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1
        assert len(tables[0].row(0)) < 129

    def test_kvpress_kill_switch_disables(self, monkeypatch, caplog):
        monkeypatch.setenv("KVPRESS_ASCEND_DISABLE_SPEC", "1")
        runner, tables = _kvpress_runner(3)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_gate_active() is True
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert proxy._pending_events == []
        assert len(tables[0].row(0)) == 129  # untouched
        assert any("KVPRESS_ASCEND_DISABLE_SPEC" in r.message for r in caplog.records)

    def test_squeeze_enabled_by_default_under_spec(self):
        runner, tables = _squeeze_runner(3)
        cfg = SqueezeConfig.from_env()
        proxy = SqueezeModelRunnerProxy(runner, cfg)
        assert proxy._spec_gate_active() is False
        proxy.execute_model(SFakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(SFakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) >= 1
        assert len(tables[0].row(0)) < 129

    def test_squeeze_kill_switch_disables(self, monkeypatch, caplog):
        monkeypatch.setenv("SQZ_ASCEND_DISABLE_SPEC", "1")
        runner, tables = _squeeze_runner(3)
        cfg = SqueezeConfig.from_env()
        proxy = SqueezeModelRunnerProxy(runner, cfg)
        assert proxy._spec_gate_active() is True
        proxy.execute_model(SFakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(SFakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert proxy._pending_events == []
        assert len(tables[0].row(0)) == 129  # untouched
        assert any("SQZ_ASCEND_DISABLE_SPEC" in r.message for r in caplog.records)

    def test_gate_only_logs_once(self, monkeypatch, caplog):
        monkeypatch.setenv("KVPRESS_ASCEND_DISABLE_SPEC", "1")
        runner, _ = _kvpress_runner(3)
        cfg = KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy._spec_gate_active()
        proxy._spec_gate_active()
        proxy._spec_gate_active()
        warnings = [r for r in caplog.records if "KVPRESS_ASCEND_DISABLE_SPEC" in r.message]
        assert len(warnings) == 1

    def test_config_exposes_gate(self):
        assert KVPressAscendConfig.from_env().allow_spec is True
        assert SqueezeConfig.from_env().allow_spec is True
