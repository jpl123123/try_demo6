# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for kvpress-ascend core logic (runnable without vllm).

Run:  /opt/anaconda3/bin/python tests/test_kvpress_ascend.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from kvpress_ascend.core.block_selection import (  # noqa: E402
    align_kept_tokens,
    block_scores_from_token_scores,
    keep_count_from_ratio,
    num_blocks_for_tokens,
    streaming_llm_block_ids,
    topk_block_ids,
    validate_kept_blocks,
)
from kvpress_ascend.core.events import KVPressEventBag, read_events  # noqa: E402
from kvpress_ascend.core.kv_readers import gather_dense_keys, key_norm_scores  # noqa: E402
from kvpress_ascend.core.state import RequestStateStore  # noqa: E402
from kvpress_ascend.presses import (  # noqa: E402
    DecodingPress,
    H2OPress,
    KnormPress,
    PyramidKVPress,
    SnapKVPress,
    StreamingLLMPress,
    TOVAPress,
    build_press,
)
from kvpress_ascend.presses.base_press import PressInput  # noqa: E402
from kvpress_ascend.integration.scheduler_patch import apply_compression_events  # noqa: E402
from kvpress_ascend.integration.worker_patch import _rewrite_row, _row_block_ids  # noqa: E402
from kvpress_ascend.simulate.fake_objects import (  # noqa: E402
    FakeBlockPool,
    FakeBlockTable,
    FakeScheduler,
    FakeSingleTypeManager,
)

PASS = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASS
    if cond:
        PASS += 1
        print(f"  ok  {name}")
    else:
        print(f"FAIL  {name} {detail}")
        raise SystemExit(1)


def test_block_selection() -> None:
    print("test_block_selection")
    assert num_blocks_for_tokens(17, 16) == 2
    assert num_blocks_for_tokens(16, 16) == 1
    assert align_kept_tokens(17, 16, pad=True) == 32
    assert keep_count_from_ratio(2048, 0.5) == 1024
    assert streaming_llm_block_ids([1, 2, 3, 4, 5], 16, 32, 32) == [1, 2, 4, 5]
    kept = topk_block_ids([1, 2, 3, 4], [0.1, 0.9, 0.3, 0.8], 3, protect_first=1)
    assert kept == [1, 2, 4], kept
    assert block_scores_from_token_scores([1.0, 2.0, 3.0, 4.0], 2, reduce="max") == [2.0, 4.0]
    validate_kept_blocks([1, 2, 3], [1, 3])
    check("block_selection", True)


def test_presses() -> None:
    print("test_presses")
    block_ids = list(range(128))
    kwargs = dict(req_id="r", block_ids=block_ids, block_size=16, total_tokens=2048, prefill_len=2048, num_layers=32)

    res = StreamingLLMPress(compression_ratio=0.5, n_sink=32).compress(PressInput(**kwargs))
    check("streamingllm", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    scores = torch.linspace(0.1, 1.0, 2048).tolist()
    res = SnapKVPress(compression_ratio=0.5, window_size=32).compress(PressInput(**kwargs, scores=scores))
    check("snapkv scored", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    res = H2OPress(compression_ratio=0.5, recent_tokens=32).compress(PressInput(**kwargs, scores=scores))
    check("h2o", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    res = PyramidKVPress(compression_ratio=0.5).compress(PressInput(**kwargs, scores=scores))
    check("pyramidkv", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    dense = torch.randn(2048, 8, 128)
    res = KnormPress(compression_ratio=0.5).compress(PressInput(**kwargs, dense_keys=dense))
    check("knorm", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    res = TOVAPress(compression_ratio=0.5).compress(PressInput(**kwargs, scores=scores))
    check("tova", len(res.kept_block_ids) == 64, str(len(res.kept_block_ids)))

    dec = DecodingPress(base_press=KnormPress(), compression_interval=8, target_size=512)
    check("decoding.should_compress", dec.should_compress(step=20, last_compress_step=0, cache_len=2048))
    check("decoding.no", not dec.should_compress(step=3, last_compress_step=0, cache_len=2048))
    res = dec.compress(PressInput(**kwargs, dense_keys=dense))
    check("decoding.compress", len(res.kept_block_ids) == 32, str(len(res.kept_block_ids)))


def test_kv_readers() -> None:
    print("test_kv_readers")
    cache = torch.randn(200, 16, 8, 32)  # [blocks, bs, heads, dim]
    dense = gather_dense_keys(cache, [1, 2, 3], 16, device="cpu")
    assert dense is not None and dense.shape == (48, 8, 32)
    scores = key_norm_scores(dense)
    check("kv_readers", scores is not None and len(scores) == 48)


def test_state_and_events() -> None:
    print("test_state_and_events")
    store = RequestStateStore()
    s = store.ensure("r1", prefill_len=100)
    check("state.ensure", s.prefill_len == 100)
    store.update_computed("r1", 50)
    check("state.update", store.get("r1").num_computed_tokens == 50)
    store.cleanup_finished(["r1"])
    check("state.cleanup", store.get("r1") is None)

    bag = KVPressEventBag([{"status": "applied", "req_id": "r1"}])
    import pickle

    bag2 = pickle.loads(pickle.dumps(bag))
    check("events.pickle", bag2.events[0]["req_id"] == "r1")


def test_worker_row_rewrite() -> None:
    print("test_worker_row_rewrite")
    table = FakeBlockTable(16, 2, 128)
    table.add_row(list(range(10, 20)), 0)
    assert _row_block_ids(table, 0) == list(range(10, 20))
    _rewrite_row(table, 0, [10, 11, 12])
    row = _row_block_ids(table, 0)
    check("worker.rewrite", row == [10, 11, 12], str(row))
    check("worker.count", int(table.num_blocks_per_row[0]) == 3)


def test_scheduler_reclaim() -> None:
    print("test_scheduler_reclaim")
    pool = FakeBlockPool(1000)
    mgr = FakeSingleTypeManager(0, pool, 16)
    before = [1, 2, 3, 4, 5, 6]
    mgr.req_to_blocks["r1"] = [type("B", (), {"block_id": b, "block_hash": f"h{b}"})() for b in before]
    mgr.num_cached_block["r1"] = 6
    scheduler = FakeScheduler([mgr])
    event = {
        "status": "applied",
        "req_id": "r1",
        "groups": [{"gid": 0, "block_ids_before": before, "block_ids_after": [1, 2, 6]}],
    }
    freed = apply_compression_events(scheduler, [event])
    check("scheduler.freed", freed == 3, str(freed))
    check("scheduler.kept", [b.block_id for b in mgr.req_to_blocks["r1"]] == [1, 2, 6])


def test_plugin_off_by_default() -> None:
    print("test_plugin_off_by_default")
    os.environ.pop("kvpress", None)
    os.environ.pop("KVPRESS_ASCEND_ENABLE", None)
    from kvpress_ascend.envs import enabled

    check("env.off", not enabled())
    os.environ["kvpress"] = "1"
    check("env.on", enabled())
    os.environ.pop("kvpress", None)


if __name__ == "__main__":
    test_block_selection()
    test_presses()
    test_kv_readers()
    test_state_and_events()
    test_worker_row_rewrite()
    test_scheduler_reclaim()
    test_plugin_off_by_default()
    print(f"\nAll {PASS} checks passed.")
