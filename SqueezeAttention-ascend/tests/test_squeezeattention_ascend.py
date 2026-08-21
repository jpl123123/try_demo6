# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for SqueezeAttention-ascend core logic (runnable without vllm).

Run:  /opt/anaconda3/bin/python tests/test_squeezeattention_ascend.py
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch  # noqa: E402

from squeezeattention_ascend.core.calibration import (  # noqa: E402
    calibrate_windows,
    cluster_layers,
    compute_layer_windows,
    global_window,
    layer_mean_scores,
)
from squeezeattention_ascend.core.drop import (  # noqa: E402
    decode_recent,
    drop_block_ids,
    kept_tokens_after_drop,
)
from squeezeattention_ascend.core.events import SqueezeEventBag, read_events  # noqa: E402
from squeezeattention_ascend.core.state import SqueezeStateStore  # noqa: E402
from squeezeattention_ascend.integration.layer_hooks import HiddenSimilarityScorer  # noqa: E402
from squeezeattention_ascend.integration.scheduler_patch import apply_drop_events  # noqa: E402
from squeezeattention_ascend.integration.worker_patch import _rewrite_row, _row_block_ids  # noqa: E402
from squeezeattention_ascend.simulate.fake_objects import (  # noqa: E402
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


def test_calibration() -> None:
    print("test_calibration")
    # Two distinct classes: layers 0..5 low importance, 6..11 high importance.
    layer_scores = [[0.1] * 100] * 6 + [[0.9] * 100] * 6
    means = layer_mean_scores(layer_scores)
    check("calibration.means", [round(m, 6) for m in means[:6]] == [0.1] * 6 and [round(m, 6) for m in means[6:]] == [0.9] * 6)
    labels, centers = cluster_layers(means, n_clusters=2)
    check("calibration.clusters", len(set(labels)) == 2, str(sorted(set(labels))))
    windows = compute_layer_windows(labels, centers, 12, ini_size=0.21, percent=0.08, prompt_len=2048)
    check("calibration.windows", len(windows) == 12)
    check("calibration.budget_conserved", abs(sum(windows) - 12 * round(0.21 * 2048)) <= 12, str(sum(windows)))
    gw = global_window(windows)
    check("calibration.global", 0 < gw <= 2048, str(gw))

    result = calibrate_windows(layer_scores, 12, 0.21, 0.08, 2048, n_clusters=2)
    check("calibration.full", result["global_window"] > 0 and len(result["windows"]) == 12)


def test_uniform_fallback() -> None:
    print("test_uniform_fallback")
    windows = compute_layer_windows([], [], 8, 0.21, 0.08, 1024)
    check("fallback.uniform", windows == [int(round(0.21 * 1024))] * 8, str(windows))


def test_drop() -> None:
    print("test_drop")
    check("drop.recent", decode_recent(430, 4) == 426)
    block_ids = list(range(129))
    kept = drop_block_ids(block_ids, 16, 430, 4)
    check("drop.kept", len(kept) == 28, str(len(kept)))
    check("drop.sink", kept[0] == 0)
    check("drop.tail", kept[-1] == 128)
    check("drop.tokens", kept_tokens_after_drop(430, 4, 16) == 448)


def test_state_and_events() -> None:
    print("test_state_and_events")
    store = SqueezeStateStore()
    s = store.ensure("r1", prefill_len=100)
    check("state.ensure", s.prefill_len == 100)
    store.cleanup_finished(["r1"])
    check("state.cleanup", store.get("r1") is None)
    bag = SqueezeEventBag([{"status": "applied", "req_id": "r1"}])
    import pickle

    check("events.pickle", pickle.loads(pickle.dumps(bag)).events[0]["req_id"] == "r1")


def test_hooks() -> None:
    print("test_hooks")

    class Attn(torch.nn.Module):
        def forward(self, x):
            return x * 1.01

    class Layer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.self_attn = Attn()

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList([Layer() for _ in range(4)])
    scorer = HiddenSimilarityScorer(model, 4)
    check("hooks.install", scorer.install())
    scorer.arm(["r1"])
    x = torch.randn(32, 8)
    for layer in model.layers:
        layer.self_attn(x)
    scorer.disarm()

    class Batch:
        query_start_loc = [0, 32]
        req_id_to_index = {"r1": 0}

    class Store:
        def __init__(self):
            self.states = {}

        def get(self, req_id):
            return self.states.setdefault(req_id, type("S", (), {"layer_scores": {}})())

    store = Store()
    ok = scorer.slice_into(store, Batch())
    check("hooks.slice", ok and any(len(v) == 32 for v in store.get("r1").layer_scores.values()))
    scorer.uninstall()


def test_worker_row_and_scheduler() -> None:
    print("test_worker_row_and_scheduler")
    table = FakeBlockTable(16, 1, 128)
    table.add_row(list(range(100, 120)), 0)
    _rewrite_row(table, 0, [100, 101, 102])
    check("worker.rewrite", _row_block_ids(table, 0) == [100, 101, 102])

    pool = FakeBlockPool(1000)
    mgr = FakeSingleTypeManager(0, pool, 16)
    before = [1, 2, 3, 4, 5]
    mgr.req_to_blocks["r1"] = [type("B", (), {"block_id": b, "block_hash": f"h{b}"})() for b in before]
    mgr.num_cached_block["r1"] = 5
    event = {
        "status": "applied",
        "req_id": "r1",
        "groups": [{"gid": 0, "block_ids_before": before, "block_ids_after": [1, 5]}],
    }
    freed = apply_drop_events(FakeScheduler([mgr]), [event])
    check("scheduler.freed", freed == 3, str(freed))


def test_env_switch() -> None:
    print("test_env_switch")
    os.environ.pop("squeeze", None)
    os.environ.pop("SQZ_ASCEND_ENABLE", None)
    from squeezeattention_ascend.envs import enabled

    check("env.off", not enabled())
    os.environ["squeeze"] = "1"
    check("env.on", enabled())
    os.environ.pop("squeeze", None)


if __name__ == "__main__":
    test_calibration()
    test_uniform_fallback()
    test_drop()
    test_state_and_events()
    test_hooks()
    test_worker_row_and_scheduler()
    test_env_switch()
    print(f"\nAll {PASS} checks passed.")
