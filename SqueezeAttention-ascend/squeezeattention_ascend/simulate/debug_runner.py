# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-side simulation / debug runner for SqueezeAttention-ascend.

Usage:
    SQZ_ASCEND_LOG=1 SQZ_ASCEND_LOG_CORE=1 \
    SQZ_ASCEND_INI_SIZE=0.21 SQZ_ASCEND_KV_CLASS3=0.08 \
    python -m squeezeattention_ascend.simulate.debug_runner

Exercises the *real* calibration core (KMeans windows), the decode drop core,
the worker runner proxy (block table rewrites, events) and the scheduler-side
block freeing on fake vLLM objects, printing the same ``[squeeze-ascend][CORE]``
/ ``[HOOK]`` logs that will appear on the NPU machine.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from squeezeattention_ascend.core.events import read_events
from squeezeattention_ascend.envs import SqueezeConfig
from squeezeattention_ascend.integration.scheduler_patch import apply_drop_events
from squeezeattention_ascend.integration.worker_patch import SqueezeModelRunnerProxy
from squeezeattention_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeScheduler,
    FakeSchedulerOutput,
    FakeSingleTypeManager,
)


class _FakeAttention(torch.nn.Module):
    """Attention stub with layer-dependent transformation.

    out = x * a_l with a_l = 1 - 2*l/(L-1), so the input/output cosine
    similarity is ~+1 for early layers, ~0 for middle layers and ~-1 for late
    layers — a clear 3-cluster signal for the KMeans calibration.
    """

    def __init__(self, hidden: int, layer_idx: int, num_layers: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.a = 1.0 - 2.0 * layer_idx / max(1, num_layers - 1)

    def forward(self, hidden_states):
        return hidden_states * self.a


class _FakeLayer(torch.nn.Module):
    def __init__(self, hidden: int, layer_idx: int, num_layers: int):
        super().__init__()
        self.self_attn = _FakeAttention(hidden, layer_idx, num_layers)


class FakeBaseRunner:
    def __init__(self, tables: list[FakeBlockTable], req_ids: list[str], num_layers: int = 24, hidden: int = 64):
        self.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), req_ids)
        self.requests: dict[str, FakeRequest] = {}
        self.cache_config = type("CC", (), {"block_size": tables[0].block_size})()
        self._num_layers = num_layers
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([_FakeLayer(hidden, i, num_layers) for i in range(num_layers)])
        self._step = 0

    def _forward_prefill(self, new_req_ids: list[str]):
        """Run the model layers over a fake flattened prefill batch.

        Simulates vLLM's eager prefill: hidden states for all prompt tokens,
        and per-request token ranges given by query_start_loc.
        """
        starts = [0]
        for req_id in new_req_ids:
            req = self.requests[req_id]
            starts.append(starts[-1] + req.num_prompt_tokens)
        self.input_batch.query_start_loc = starts
        total = starts[-1]
        hidden = torch.randn(total, 64)
        x = hidden
        for layer in self.model.layers:
            x = layer.self_attn(x)
        return x

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._step += 1
        new_req_ids = [r for r in scheduler_output.scheduled_new_reqs]
        if new_req_ids:
            self._forward_prefill(new_req_ids)
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None and cached.req_ids:
            for req_id in cached.req_ids:
                idx = self.input_batch.req_id_to_index[req_id]
                for table in self.input_batch.block_table.block_tables:
                    n = int(table.num_blocks_per_row[idx])
                    if n < table.max_num_blocks_per_req:
                        table.append_row([self._step * 1000 + idx], idx)
                req = self.requests.get(req_id)
                if req is not None:
                    req.num_computed_tokens += 1
        return None

    def sample_tokens(self, *args, **kwargs):
        return type("Out", (), {})()


def _make_scenario():
    cfg = SqueezeConfig.from_env()
    req_ids = ["req-A", "req-B"]
    prompt_lens = [2048, 4096]
    block_size = 16
    tables = [FakeBlockTable(block_size, len(req_ids), 4096)]
    runner = FakeBaseRunner(tables, req_ids)
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)
    for i, plen in enumerate(prompt_lens):
        n_blocks = (plen + block_size - 1) // block_size
        tables[0].add_row(list(range(i * 1000 + 1, i * 1000 + 1 + n_blocks)), i)
    proxy = SqueezeModelRunnerProxy(runner, cfg)
    return cfg, runner, proxy, tables


def _simulate() -> dict:
    cfg, runner, proxy, tables = _make_scenario()
    print("=" * 100)
    print(f"[simulate] scenario ini_size={cfg.ini_size} kv_class3={cfg.kv_class3} "
          f"start_size={cfg.start_size} interval={cfg.decode_drop_interval}")
    print("=" * 100)

    # Step 1: prefill step for both requests (hooks armed and sliced).
    out1 = FakeSchedulerOutput(new=["req-A", "req-B"], cached=[], finished=[])
    proxy.execute_model(out1)

    # Step 2: prefill completed -> calibration + prefill drop.
    cached = [("req-A", 2048), ("req-B", 4096)]
    out2 = FakeSchedulerOutput(cached=cached, new=[], finished=[])
    proxy.execute_model(out2)

    # Steps 3..6: decode; periodic drops fire per interval.
    for step in range(3, 8):
        cached = [("req-A", 2048 + step), ("req-B", 4096 + step)]
        out = FakeSchedulerOutput(cached=cached, new=[], finished=[])
        proxy.execute_model(out)

    sample_out = proxy.sample_tokens()
    events = read_events(sample_out)
    if not events:
        events = list(proxy._pending_events)

    # Scheduler-side block freeing: process events in order exactly like the
    # engine core does — the scheduler row for a request equals the worker's
    # pre-drop row when the event is consumed.
    managers = [FakeSingleTypeManager(0, FakeBlockPool(100000), tables[0].block_size)]
    for event in events:
        req_id = event.get("req_id")
        for group in event.get("groups", []):
            before = group.get("block_ids_before", [])
            managers[0].req_to_blocks[req_id] = [
                type("B", (), {"block_id": b, "block_hash": f"h{b}"})() for b in before
            ]
            managers[0].num_cached_block[req_id] = len(before)
        apply_drop_events(FakeScheduler(managers), [event])
    freed = len(managers[0].block_pool.freed)
    print(f"[simulate] scheduler freed {freed} blocks across {len(events)} events")
    for event in events:
        print(
            f"[simulate] event req={event['req_id']} stage={event['stage']} "
            f"reason={event['reason']} cache_len_after={event['cache_len_after']}"
        )
    return {"events": events, "freed": freed}


def _run_self_suite() -> int:
    """Self-check CLI (skill §2.4): run this package's own offline tests.

    Usage: ``python -m squeezeattention_ascend.simulate --suite`` — executes
    every ``tests/test_*.py`` with its plain-python ``__main__`` runner; no
    pytest dependency.
    """
    import runpy  # noqa: PLC0415

    pkg_root = Path(__file__).resolve().parents[2]  # SqueezeAttention-ascend/
    test_dir = pkg_root / "tests"
    if not test_dir.is_dir():
        print("[simulate --suite] no tests/ directory found")
        return 1
    failures = 0
    for path in sorted(test_dir.glob("test_*.py")):
        try:
            runpy.run_path(str(path), run_name="__main__")
            print(f"[simulate --suite] ok  {path.name}")
        except SystemExit as exc:
            if exc.code:
                failures += 1
                print(f"[simulate --suite] FAIL {path.name}")
        except Exception as exc:  # noqa: BLE001
            failures += 1
            print(f"[simulate --suite] FAIL {path.name}: {type(exc).__name__}: {exc}")
    print(f"[simulate --suite] {'all passed' if not failures else f'{failures} failed'}")
    return 1 if failures else 0


def main() -> int:
    if "--suite" in sys.argv:
        return _run_self_suite()
    os.environ.setdefault("SQZ_ASCEND_LOG", "1")
    os.environ.setdefault("SQZ_ASCEND_LOG_CORE", "1")
    os.environ.setdefault("squeeze", "1")
    result = _simulate()
    core_lines = [e for e in result["events"]]
    print(
        f"[simulate] done; {len(core_lines)} drop events; verify the "
        "[squeeze-ascend][CORE] calibration/drop lines above."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
