"""Runtime-error coverage: block-table rewrite failures and invalid kept sets.

The worker rewrite path must be fail-soft: an unreadable or unwritable table
must not crash `execute_model`; the scheduler-side validation must reject
duplicates, unknown ids, and oversized kept lists with the documented error.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.integration.scheduler_patch import apply_compression_events
from kvpress_ascend.integration.worker_patch import _rewrite_row, _row_block_ids
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeScheduler,
    FakeSingleTypeManager,
)

from plugin import build_applied_event, fake_blocks, make_group_payload


@pytest.mark.runtime_errors
class TestBlockTableRewrite:
    def test_row_read_missing_np(self, faulty_block_table):
        table = faulty_block_table("np_missing")
        assert _row_block_ids(table, 0) == []  # graceful empty read

    def test_row_write_failure_is_soft(self, faulty_block_table):
        table = faulty_block_table("add_row_raises")
        # add_row raises; the helper must return False, not throw.
        assert _rewrite_row(table, 0, [1, 2]) is False

    def test_row_write_missing_count(self, faulty_block_table):
        table = faulty_block_table("count_missing")
        # num_blocks_per_row deleted: helper tolerates and still writes ids.
        assert _rewrite_row(table, 0, [7, 8, 9]) is True

    def test_short_buffer_rewrite(self, faulty_block_table):
        table = faulty_block_table("buffer_short")
        # Buffer narrower than the kept list: no crash; best-effort.
        _rewrite_row(table, 0, [1, 2, 3, 4, 5, 6, 7, 8, 9])
        row = _row_block_ids(table, 0)
        assert len(row) <= 4  # only the surviving buffer width

    def test_rewrite_then_read_roundtrip(self, fake_tables):
        table = fake_tables(num_reqs=1)[0]
        table.add_row(list(range(10, 20)), 0)
        _rewrite_row(table, 0, [10, 11, 12])
        assert _row_block_ids(table, 0) == [10, 11, 12]
        assert int(table.num_blocks_per_row[0]) == 3


@pytest.mark.runtime_errors
class TestSchedulerReclaimValidation:
    def _manager(self, before: list[int]):
        pool = FakeBlockPool(1000)
        mgr = FakeSingleTypeManager(0, pool, 16)
        mgr.req_to_blocks["r1"] = fake_blocks(before)
        mgr.num_cached_block["r1"] = len(before)
        return mgr

    def test_duplicate_kept_ids_rejected(self):
        mgr = self._manager([1, 2, 3, 4])
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3, 4], [1, 1])])
        with pytest.raises(ValueError):
            apply_compression_events(FakeScheduler([mgr]), [event])

    def test_unknown_kept_ids_skipped_not_crash(self):
        mgr = self._manager([1, 2, 3, 4])
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3, 4], [1, 99])])
        # Unknown block: the event is skipped with a warning; no exception.
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0

    def test_oversized_kept_list_rejected(self):
        mgr = self._manager([1, 2, 3])
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3], [1, 2, 3, 4])])
        with pytest.raises(ValueError):
            apply_compression_events(FakeScheduler([mgr]), [event])

    def test_missing_manager_for_gid_is_noop(self):
        mgr = self._manager([1, 2, 3])
        event = build_applied_event("r1", [make_group_payload(3, [1, 2, 3], [1, 2])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0

    def test_missing_block_pool_is_noop(self):
        mgr = self._manager([1, 2, 3])
        mgr.block_pool = None
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3], [1, 2])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0

    def test_free_rejects_bad_blocks(self):
        mgr = self._manager([1, 2, 3])

        class BadPool(FakeBlockPool):
            def free_blocks(self, blocks):
                raise RuntimeError("simulated free failure")

        mgr.block_pool = BadPool(1000)
        event = build_applied_event("r1", [make_group_payload(0, [1, 2, 3], [1, 2])])
        freed = apply_compression_events(FakeScheduler([mgr]), [event])
        assert freed == 0  # free failure logged, not raised
