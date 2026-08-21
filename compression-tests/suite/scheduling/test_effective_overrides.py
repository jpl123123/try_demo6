"""Scheduling coverage: effective-input overrides (the MTP-safe machinery).

Ported from triattention: after block-table compression, per-request
positions / slot mapping / seq_lens must be rebased to the compacted
coordinate space, otherwise the new token's KV write lands beyond the
rewritten row (zeroed tail → block 0) and MTP drafts read garbage.

Also covers: tail protection (blocks covering in-flight draft slots are
always kept) and stale ``new_block_ids`` trimming under async scheduling.
"""

from __future__ import annotations

import numpy as np
import pytest

from kvpress_ascend.core.overrides import (
    RequestOverride,
    blocks_needed_for,
    build_effective_slot_positions,
    build_request_overrides,
    clamp_seq_len_to_capacity,
    effective_base_before_step,
    effective_seq_len,
)
from kvpress_ascend.core.state import RequestStateStore
from kvpress_ascend.integration.input_override import (
    assert_overrides_consumed,
    clear_active_overrides,
    make_patched_prepare_inputs,
    set_active_overrides,
)
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.simulate.fake_objects import FakeSchedulerOutput
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner
from kvpress_ascend.simulate.fake_objects import FakeBlockTable, FakeRequest


@pytest.fixture(autouse=True)
def _enable_tool(monkeypatch):
    monkeypatch.setenv("kvpress", "1")
    monkeypatch.delenv("KVPRESS_ASCEND_DISABLE_SPEC", raising=False)


# ---------------------------------------------------------------------------
# pure math
# ---------------------------------------------------------------------------

class _State:
    def __init__(self, cache_len_after=1024, nct_at_compress=2048, compression_count=1):
        self.cache_len_after = cache_len_after
        self.nct_at_compress = nct_at_compress
        self.compression_count = compression_count


@pytest.mark.scheduling
class TestOverrideMath:
    def test_effective_base_stable_path(self):
        state = _State(cache_len_after=1024, nct_at_compress=2048)
        # One decode token since compression: effective base advances by 1.
        assert effective_base_before_step(state=state, scheduler_nct=2049) == 1025
        assert effective_base_before_step(state=state, scheduler_nct=2048) == 1024
        # No compression anchor → no override.
        assert effective_base_before_step(state=None, scheduler_nct=2048) is None
        assert effective_base_before_step(state=_State(compression_count=0), scheduler_nct=2048) is None

    def test_build_request_overrides(self):
        store = RequestStateStore()
        state = store.ensure("r1", prefill_len=2048)
        state.compression_count = 1
        state.cache_len_after = 1024
        state.nct_at_compress = 2048
        out = FakeSchedulerOutput(cached=[("r1", 2049)], new=[])
        overrides = build_request_overrides(
            state_store=store,
            scheduler_output=out,
            req_id_to_index={"r1": 0},
        )
        assert 0 in overrides
        assert overrides[0].effective_base == 1025
        assert overrides[0].pos_delta == 1025 - 2049

    def test_never_compressed_requests_get_no_override(self):
        store = RequestStateStore()
        store.ensure("r1", prefill_len=2048)  # compression_count stays 0
        out = FakeSchedulerOutput(cached=[("r1", 2049)], new=[])
        overrides = build_request_overrides(
            state_store=store,
            scheduler_output=out,
            req_id_to_index={"r1": 0},
        )
        assert overrides == {}

    def test_build_effective_slot_positions(self):
        positions = np.array([2048, 2049, 2048, 2049, 2050], dtype=np.int64)
        req_indices = np.array([0, 0, 1, 1, 1], dtype=np.int64)
        overrides = {
            0: RequestOverride(req_idx=0, effective_base=1024, pos_delta=-1024),
            1: RequestOverride(req_idx=1, effective_base=2048, pos_delta=0),
        }
        out = build_effective_slot_positions(
            positions_np=positions,
            req_indices=req_indices,
            overrides=overrides,
        )
        assert out is not None
        assert list(out[:2]) == [1024, 1025]  # request 0 rebased
        assert list(out[2:]) == [2048, 2049, 2050]  # request 1 delta 0 → unchanged
        # No overrides → None (native positions kept).
        assert build_effective_slot_positions(
            positions_np=positions,
            req_indices=req_indices,
            overrides={},
        ) is None

    def test_seq_len_and_clamp(self):
        assert effective_seq_len(1024, 4) == 1028
        assert clamp_seq_len_to_capacity(1028, 1040) == 1028
        assert clamp_seq_len_to_capacity(1028, 1024) == 1024
        assert clamp_seq_len_to_capacity(1028, None) == 1028

    def test_blocks_needed(self):
        assert blocks_needed_for(1024, 16) == 64
        assert blocks_needed_for(1025, 16) == 65
        assert blocks_needed_for(0, 16) == 0


# ---------------------------------------------------------------------------
# patched _prepare_inputs integration
# ---------------------------------------------------------------------------

class _SchedulerOutput:
    total_num_scheduled_tokens = 2


class _NpBuffer:
    def __init__(self, data):
        self.np = data


class _FakeBlockTable:
    """v0.23-style: compute_slot_mapping(num_reqs, query_start_loc, positions)."""

    def __init__(self, block_size=16):
        self.block_size = block_size
        self.last_positions = None

    def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
        self.last_positions = positions.clone()


class _FakeMultiGroupBlockTable:
    """Mirror of MultiGroupBlockTable: forwards the Triton-kernel call."""

    def __init__(self, tables):
        self.block_tables = tables

    def compute_slot_mapping(self, num_reqs, query_start_loc, positions):
        for table in self.block_tables:
            table.compute_slot_mapping(num_reqs, query_start_loc, positions)


class _FakeInputBatch:
    def __init__(self, num_reqs):
        self.num_reqs = num_reqs
        self.req_id_to_index = {"r1": 0}
        self.num_computed_tokens_cpu = np.array([2049], dtype=np.int32)
        self.block_table = _FakeMultiGroupBlockTable([_FakeBlockTable(16)])


class _FakeRunner:
    """Mirror of the NPUModelRunner surface the patched prep touches."""

    def __init__(self, num_reqs=1, total_tokens=2):
        self.input_batch = _FakeInputBatch(num_reqs)
        self.arange_np = np.arange(num_reqs, dtype=np.int64)
        # positions after original prep: nct + arange(q_len)
        self.positions = _NpBuffer(np.array([2048, 2049], dtype=np.int64)[:total_tokens])
        self.seq_lens = _NpBuffer(np.array([2050], dtype=np.int64))
        self.optimistic_seq_lens_cpu = np.array([2050], dtype=np.int64)
        self.query_start_loc = _NpBuffer(np.array([0, 2], dtype=np.int64))
        self.device = "cpu"
        self.prep_called = False

    def original_prepare_inputs(self, scheduler_output, num_scheduled_tokens):
        self.prep_called = True
        return "out"


@pytest.mark.scheduling
class TestPatchedPrepareInputs:
    def _make(self):
        runner = _FakeRunner()
        # Wrap the UNBOUND method (as the installer does on the runner class).
        patched = make_patched_prepare_inputs(_FakeRunner.original_prepare_inputs)
        return runner, patched

    def test_overrides_rebase_positions_and_seq_lens(self):
        runner, patched = self._make()
        set_active_overrides({0: RequestOverride(req_idx=0, effective_base=1024, pos_delta=-1024)})
        try:
            result = patched(runner, _SchedulerOutput(), np.array([2], dtype=np.int64))
        finally:
            clear_active_overrides()
        assert result == "out"
        assert runner.prep_called
        # Slot mapping recomputed from rebased positions [1024, 1025].
        recorded = runner.input_batch.block_table.block_tables[0].last_positions
        assert recorded is not None
        assert list(recorded.numpy()) == [1024, 1025]
        # seq_lens overwritten to effective base + q_len = 1026.
        assert int(runner.seq_lens.np[0]) == 1026
        assert int(runner.optimistic_seq_lens_cpu[0]) == 1026

    def test_no_overrides_passthrough(self):
        runner, patched = self._make()
        result = patched(runner, _SchedulerOutput(), np.array([2], dtype=np.int64))
        assert result == "out"
        assert runner.input_batch.block_table.block_tables[0].last_positions is None

    def test_consumed_marker(self):
        runner, patched = self._make()
        set_active_overrides({0: RequestOverride(req_idx=0, effective_base=1, pos_delta=-1)})
        try:
            patched(runner, _SchedulerOutput(), np.array([1], dtype=np.int64))
            assert_overrides_consumed()  # must not raise
        finally:
            clear_active_overrides()

    def test_unconsumed_overrides_fail_loud(self):
        set_active_overrides({0: RequestOverride(req_idx=0, effective_base=1, pos_delta=-1)})
        try:
            with pytest.raises(RuntimeError):
                assert_overrides_consumed()
        finally:
            clear_active_overrides()


# ---------------------------------------------------------------------------
# worker integration: MTP-safe compression
# ---------------------------------------------------------------------------

def _mtp_runner(spec_tokens=3):
    tables = [FakeBlockTable(16, 1, 4096)]
    runner = FakeBaseRunner(tables, ["r1"])
    runner.requests["r1"] = FakeRequest("r1", 2048)
    runner.num_spec_tokens = spec_tokens
    runner.speculative_config = type("SC", (), {"num_speculative_tokens": spec_tokens})()
    tables[0].add_row(list(range(1, 129)), 0)
    return runner, tables


@pytest.mark.scheduling
class TestMtpSafeWorker:
    def test_compression_enabled_by_default_under_spec(self):
        runner, tables = _mtp_runner()
        cfg = __import__("kvpress_ascend.envs", fromlist=["KVPressAscendConfig"]).KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_decode_active is True
        assert proxy._spec_gate_active() is False  # enabled by default now
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert len(proxy._pending_events) == 1
        assert len(tables[0].row(0)) < 129

    def test_kill_switch_disables(self, monkeypatch):
        monkeypatch.setenv("KVPRESS_ASCEND_DISABLE_SPEC", "1")
        runner, tables = _mtp_runner()
        cfg = __import__("kvpress_ascend.envs", fromlist=["KVPressAscendConfig"]).KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        assert proxy._spec_gate_active() is True
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert proxy._pending_events == []
        assert len(tables[0].row(0)) == 129

    def test_tail_blocks_always_kept(self):
        runner, tables = _mtp_runner(spec_tokens=3)
        cfg = __import__("kvpress_ascend.envs", fromlist=["KVPressAscendConfig"]).KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        event = proxy._pending_events[0]
        before = event["groups"][0]["block_ids_before"]
        after = event["groups"][0]["block_ids_after"]
        # Tail protection: the last block (draft slots for base..base+3) survives.
        assert before[-1] in after
        assert after[-1] == before[-1]

    def test_stale_new_block_ids_trimmed(self):
        runner, tables = _mtp_runner()
        cfg = __import__("kvpress_ascend.envs", fromlist=["KVPressAscendConfig"]).KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        # Compression step: after it, kept ≈ 64 blocks; the scheduler's stale
        # view would send new_block_ids for 129+ blocks. The worker must trim.
        out = FakeSchedulerOutput(cached=[("r1", 2048)], new=[])
        out.scheduled_cached_reqs.new_block_ids = [[9001] * 130]
        out.num_scheduled_tokens = {"r1": 4}
        proxy.execute_model(out)
        trimmed = out.scheduled_cached_reqs.new_block_ids[0]
        assert len(trimmed) <= 66  # kept(~64) + this step's need (≤2) + draft pad

    def test_overrides_armed_during_base_execute(self):
        runner, tables = _mtp_runner()
        cfg = __import__("kvpress_ascend.envs", fromlist=["KVPressAscendConfig"]).KVPressAscendConfig.from_env()
        proxy = KVPressModelRunner(runner, cfg)
        seen = {}

        original_execute = runner.execute_model

        def recording_execute(scheduler_output, intermediate_tensors=None):
            from kvpress_ascend.integration.input_override import active_overrides

            seen["overrides"] = dict(active_overrides())
            return original_execute(scheduler_output, intermediate_tensors=intermediate_tensors)

        runner.execute_model = recording_execute
        proxy.execute_model(FakeSchedulerOutput(new=["r1"], cached=[]))
        proxy.execute_model(FakeSchedulerOutput(cached=[("r1", 2048)], new=[]))
        assert "overrides" in seen
        assert 0 in seen["overrides"]
        assert seen["overrides"][0].effective_base < 2048
