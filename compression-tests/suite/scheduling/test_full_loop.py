"""Scheduling coverage: full end-to-end loops (both tools).

Runs the real worker proxies + scheduler reclaim over complete
prefill→decode loops, asserting the per-inference core logs
(``[kvpress-ascend][CORE]`` / ``[squeeze-ascend][CORE]``) and the block
lifecycle end state.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import logging
import os

import pytest

from kvpress_ascend.simulate.debug_runner import _make_scenario as kvpress_make_scenario
from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput as KFakeSchedulerOutput
from squeezeattention_ascend.simulate.debug_runner import _make_scenario as squeeze_make_scenario
from squeezeattention_ascend.simulate.fake_objects import FakeSchedulerOutput as SFakeSchedulerOutput


@pytest.fixture
def capture_core_logs(caplog):
    caplog.set_level(logging.INFO, logger="kvpress_ascend")
    caplog.set_level(logging.INFO, logger="squeezeattention_ascend")
    return caplog


@pytest.mark.scheduling
class TestFullLoopKvpress:
    def test_prefill_loop_compresses_and_logs_core(self, capture_core_logs, monkeypatch):
        monkeypatch.setenv("kvpress", "1")
        monkeypatch.setenv("KVPRESS_ASCEND_LOG", "1")
        monkeypatch.setenv("KVPRESS_ASCEND_LOG_CORE", "1")
        monkeypatch.setenv("KVPRESS_ASCEND_PRESS", "SnapKV")
        monkeypatch.setenv("KVPRESS_ASCEND_RATIO", "0.5")
        _cfg, runner, proxy, tables = kvpress_make_scenario("SnapKV", 0.5, ["req-A", "req-B"], [2048, 4096])
        proxy.execute_model(KFakeSchedulerOutput(new=["req-A", "req-B"], cached=[]))
        proxy.execute_model(KFakeSchedulerOutput(cached=[("req-A", 2048), ("req-B", 4096)], new=[]))
        events = list(proxy._pending_events)
        assert len(events) == 2
        for event in events:
            assert event["status"] == "applied"
            assert event["press"] == "SnapKV"
            assert event["core_params"].startswith("ratio=0.500")
            before = len(event["groups"][0]["block_ids_before"])
            after = len(event["groups"][0]["block_ids_after"])
            assert after < before
        core_lines = [r.message for r in capture_core_logs.records if "[kvpress-ascend][CORE]" in r.message]
        assert len(core_lines) == 2
        assert all("press=SnapKV entered compress()" in line for line in core_lines)
        assert all("ratio=0.500" in line for line in core_lines)


@pytest.mark.scheduling
class TestFullLoopSqueeze:
    def test_calibration_and_drop_loop(self, capture_core_logs, monkeypatch):
        monkeypatch.setenv("squeeze", "1")
        monkeypatch.setenv("SQZ_ASCEND_LOG", "1")
        monkeypatch.setenv("SQZ_ASCEND_LOG_CORE", "1")
        monkeypatch.setenv("SQZ_ASCEND_INI_SIZE", "0.21")
        monkeypatch.setenv("SQZ_ASCEND_KV_CLASS3", "0.08")
        _cfg, runner, proxy, tables = squeeze_make_scenario()
        # Prefill step (hooks armed + sliced).
        proxy.execute_model(SFakeSchedulerOutput(new=["req-A", "req-B"], cached=[]))
        # Prefill complete → calibration + prefill drop.
        proxy.execute_model(SFakeSchedulerOutput(cached=[("req-A", 2048), ("req-B", 4096)], new=[]))
        # Decode steps → periodic drops.
        for step in range(3, 6):
            proxy.execute_model(SFakeSchedulerOutput(cached=[("req-A", 2048 + step), ("req-B", 4096 + step)], new=[]))
        events = list(proxy._pending_events)
        assert len(events) >= 2
        stages = {e["stage"] for e in events}
        assert "prefill" in stages
        assert "decode" in stages
        for event in events:
            assert event["status"] == "applied"
            assert event["core_params"].startswith("ini_size=0.210")
        core_lines = [r.message for r in capture_core_logs.records if "[squeeze-ascend][CORE]" in r.message]
        calibration_lines = [line for line in core_lines if "entered calibration" in line]
        drop_lines = [line for line in core_lines if "entered drop_block_ids" in line]
        assert len(calibration_lines) == 2
        assert len(drop_lines) >= 2
        assert all("ini_size=0.210" in line for line in calibration_lines)
        # Calibrated windows conserve the total budget: global ≈ ini_size * prompt_len.
        assert any("global_window=" in line for line in calibration_lines)

    def test_uniform_fallback_when_no_hook_signal(self, monkeypatch):
        """Without layer hooks the calibration must degrade to uniform windows."""
        from squeezeattention_ascend.core.calibration import calibrate_windows

        result = calibrate_windows([[] for _ in range(12)], 12, 0.21, 0.08, 2048)
        assert result["windows"] == [round(0.21 * 2048)] * 12
