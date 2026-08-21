"""L2 end-to-end numerical invariants (skill §4.5 — one-vote-veto level).

Drives the REAL kvpress worker proxy over the L2 step driver for multiple
steps crossing block/compression boundaries and asserts:

    I1 unpatched smoke: no compression -> visible == all written tokens
       (mock fidelity smoke, G24);
    I2 after compression: visible set == (kept blocks from the pre-step
       snapshot) U (tokens written since the snapshot);
    I3 the latest token is always visible;
    I4 no fully-unwritten block in any row; row padding < block_size.

Set semantics throughout (G29: attention is order-agnostic over keys).

Fidelity: L2 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput

from step_driver import L2StepDriver, make_decode_step, make_prefill_step


def _build(compression_on: bool, monkeypatch, ratio: float = 0.5):
    monkeypatch.setenv("kvpress", "1" if compression_on else "0")
    monkeypatch.setenv("KVPRESS_ASCEND_PRESS", "StreamingLLM")
    monkeypatch.setenv("KVPRESS_ASCEND_RATIO", str(ratio))
    monkeypatch.setenv("KVPRESS_ASCEND_START_SIZE", "32")
    driver = L2StepDriver(block_size=16, heads=4, dim=32)
    driver.add_request("r1", 2048)
    runner, tables = driver.make_runner_and_tables(["r1"])
    # Prefill block rows (simulating engine-core allocation before the loop).
    n_blocks = (2048 + 15) // 16
    for i in range(n_blocks):
        block_id = i
        driver.reqs["r1"].blocks[block_id] = i * 16
        driver._observe_block(block_id)
        tables[0].append_row([block_id], 0)
    cfg = KVPressAscendConfig.from_env()
    proxy = KVPressModelRunner(runner, cfg)
    return driver, runner, proxy


@pytest.fixture(autouse=True)
def _clear_env(monkeypatch):
    monkeypatch.delenv("kvpress", raising=False)
    monkeypatch.delenv("KVPRESS_ASCEND_PRESS", raising=False)
    monkeypatch.delenv("KVPRESS_ASCEND_RATIO", raising=False)
    monkeypatch.delenv("KVPRESS_ASCEND_START_SIZE", raising=False)


@pytest.mark.scheduling
class TestL2NumericalInvariants:
    def test_unpatched_smoke_visible_equals_written(self, monkeypatch):
        """I1: with compression off the row exposes every written token."""
        driver, runner, proxy = _build(compression_on=False, monkeypatch=monkeypatch)
        pre = driver.pre_snapshot(runner)
        proxy.execute_model(make_prefill_step(["r1"], {"r1": 2048}))
        events = list(proxy._pending_events)
        assert events == []
        # Write the prompt tokens (as the forward would).
        driver._write_tokens("r1", 2048)
        driver.check_unpatched_smoke(runner, ["r1"])
        assert driver.current_row(runner, "r1") == pre["r1"]["row"]  # untouched

    def test_compression_invariant_over_many_steps(self, monkeypatch):
        """I2/I3/I4 across prefill + several decode steps (crossing the
        compression boundary at least once)."""
        driver, runner, proxy = _build(compression_on=True, monkeypatch=monkeypatch)
        # Step 1: prefill. Write prompt tokens AFTER the step (forward
        # semantics); compression is anchored on the pre-step row and fires
        # at the next step's start.
        proxy.execute_model(make_prefill_step(["r1"], {"r1": 2048}))
        driver._write_tokens("r1", 2048)
        # Step 2: prefill complete -> compression fires at the start of this
        # step, anchored on the pre-step (full prefill) row.
        pre2 = driver.pre_snapshot(runner)
        events = driver.run_step(
            proxy, runner,
            FakeSchedulerOutput(cached=[("r1", 2048)], new=[]),
            scheduled={"r1": 1},
        )
        driver.check_compressed_invariants(runner, "r1", pre2, events)
        assert len(events) == 1
        assert events[0]["status"] == "applied"
        kept_first = events[0]["groups"][0]["block_ids_after"]
        # Steps 3..6: plain decode growth. No new compression (non-decoding
        # press), so the reference stays anchored on the first event's kept
        # set plus every token written since the step-2 snapshot.
        for nct in range(2049, 2053):
            pre = driver.pre_snapshot(runner)
            events = driver.run_step(
                proxy, runner,
                FakeSchedulerOutput(cached=[("r1", nct)], new=[]),
                scheduled={"r1": 1},
            )
            assert events == []
            row = driver.current_row(runner, "r1")
            visible = driver.visible_tokens("r1", row)
            reference = driver.reference_tokens("r1", pre2, kept_first)
            assert visible == reference, (
                f"I2 failed at nct={nct}: visible={sorted(visible)[:8]}... "
                f"reference={sorted(reference)[:8]}..."
            )
            assert driver.reqs["r1"].written - 1 in visible  # I3
            for block_id in row:  # I4
                assert driver.reqs["r1"].blocks[block_id] < driver.reqs["r1"].written

    def test_latest_token_always_visible_after_compression(self, monkeypatch):
        driver, runner, proxy = _build(compression_on=True, monkeypatch=monkeypatch)
        proxy.execute_model(make_prefill_step(["r1"], {"r1": 2048}))
        driver._write_tokens("r1", 2048)
        pre = driver.pre_snapshot(runner)
        events = driver.run_step(
            proxy, runner,
            FakeSchedulerOutput(cached=[("r1", 2048)], new=[]),
            scheduled={"r1": 1},
        )
        row = driver.current_row(runner, "r1")
        visible = driver.visible_tokens("r1", row)
        assert driver.reqs["r1"].written - 1 in visible  # I3
        assert len(events) == 1

    def test_kept_set_is_subset_of_pre_step_row(self, monkeypatch):
        driver, runner, proxy = _build(compression_on=True, monkeypatch=monkeypatch)
        proxy.execute_model(make_prefill_step(["r1"], {"r1": 2048}))
        driver._write_tokens("r1", 2048)
        pre = driver.pre_snapshot(runner)
        events = driver.run_step(
            proxy, runner,
            FakeSchedulerOutput(cached=[("r1", 2048)], new=[]),
            scheduled={"r1": 1},
        )
        kept = events[0]["groups"][0]["block_ids_after"]
        assert set(kept).issubset(set(pre["r1"]["row"]))
