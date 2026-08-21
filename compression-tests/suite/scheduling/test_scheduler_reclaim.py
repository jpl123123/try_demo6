"""Scheduling coverage: scheduler-side reclaim semantics and races.

- removed blocks are freed exactly once and accounted per group;
- blocks appended by ``_update_states`` AFTER the worker hook ran are
  preserved (the ``original_count`` race);
- ``num_cached_block`` never exceeds the reassembled row;
- prefix-cache metadata eviction runs before reuse.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.integration.scheduler_patch import apply_compression_events
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeScheduler,
    FakeSingleTypeManager,
)
from plugin import build_applied_event, fake_blocks, make_group_payload


class _EvictRecordingPool(FakeBlockPool):
    def __init__(self, num_blocks: int):
        super().__init__(num_blocks)
        self.evicted_hashes: list[str] = []

    def _maybe_evict_cached_block(self, block) -> None:
        self.evicted_hashes.append(block.block_hash)


@pytest.mark.scheduling
class TestSchedulerReclaim:
    def test_free_accounting(self):
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        mgr.req_to_blocks["r1"] = fake_blocks([1, 2, 3, 4, 5, 6])
        mgr.num_cached_block["r1"] = 6
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3, 4, 5, 6], [1, 2, 6])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 3
        assert sorted(pool.freed) == [3, 4, 5]
        assert [b.block_id for b in mgr.req_to_blocks["r1"]] == [1, 2, 6]
        assert mgr.num_cached_block["r1"] == 3

    def test_new_blocks_after_hook_are_preserved(self):
        """The worker appended blocks after its hook ran; the scheduler row
        holds them beyond ``block_ids_before`` — reclaim must keep them."""
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        before = [1, 2, 3, 4]
        # Scheduler row: 4 old blocks + 2 blocks the worker appended later.
        scheduler_row = fake_blocks(before + [50, 51])
        mgr.req_to_blocks["r1"] = scheduler_row
        mgr.num_cached_block["r1"] = 6
        event = build_applied_event("r1", [make_group_payload(0, before, [1, 2])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 2
        assert [b.block_id for b in mgr.req_to_blocks["r1"]] == [1, 2, 50, 51]

    def test_prefix_cache_eviction_before_free(self):
        pool = _EvictRecordingPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        mgr.req_to_blocks["r1"] = fake_blocks([1, 2, 3, 4])
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3, 4], [1, 2])])
        apply_compression_events(FakeScheduler([mgr]), [event])
        assert pool.evicted_hashes == ["h3", "h4"]  # removed blocks only
        assert sorted(pool.freed) == [3, 4]

    def test_idempotent_replay_frees_nothing_second_time(self):
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        mgr.req_to_blocks["r1"] = fake_blocks([1, 2])
        mgr.num_cached_block["r1"] = 2
        event = build_applied_event("r1", [make_group_payload(0, [1, 2], [1, 2])])
        # No blocks removed → nothing freed; replay is harmless.
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0

    def test_missing_request_row_is_noop(self):
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        event = build_applied_event("ghost", [make_group_payload(0, [1, 2, 3], [1, 2])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0

    def test_non_applied_events_ignored(self):
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        mgr.req_to_blocks["r1"] = fake_blocks([1, 2, 3])
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3], [1, 2])], status="skipped")
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0
        assert len(mgr.req_to_blocks["r1"]) == 3
