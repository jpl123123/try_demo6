# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""CPU-side simulation / debug runner for kvpress-ascend.

Usage:
    KVPRESS_ASCEND_LOG=1 KVPRESS_ASCEND_LOG_CORE=1 \
    KVPRESS_ASCEND_PRESS=SnapKV KVPRESS_ASCEND_RATIO=0.5 \
    python -m kvpress_ascend.simulate

This exercises the *real* press cores, the worker runner proxy (block table
rewrites, event building) and the scheduler-side block freeing on fake vLLM
objects, and prints the same ``[kvpress-ascend][CORE]`` / ``[HOOK]`` logs that
will appear on the NPU machine.  It is the "simulated debug" requested for a
machine without NPU access.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from kvpress_ascend.core.events import read_events
from kvpress_ascend.core.state import RequestStateStore
from kvpress_ascend.envs import KVPressAscendConfig
from kvpress_ascend.integration.scheduler_patch import apply_compression_events
from kvpress_ascend.integration.worker_patch import KVPressModelRunner
from kvpress_ascend.presses import build_press
from kvpress_ascend.simulate.fake_objects import (
    FakeBlockPool,
    FakeBlockTable,
    FakeInputBatch,
    FakeMultiGroupBlockTable,
    FakeRequest,
    FakeScheduler,
    FakeSchedulerOutput,
    FakeSingleTypeManager,
)


class FakeBaseRunner:
    """Mirror of the vllm-ascend model-runner surface used by the proxy."""

    def __init__(self, tables: list[FakeBlockTable], req_ids: list[str], num_layers: int = 32):
        self.input_batch = FakeInputBatch(FakeMultiGroupBlockTable(tables), req_ids)
        self.requests: dict[str, FakeRequest] = {}
        self.cache_config = type("CC", (), {"block_size": tables[0].block_size})()
        self.kv_cache: dict[str, torch.Tensor] = {}
        self._num_layers = num_layers
        self._executed_steps = 0
        self.last_output = None
        self.model = type("M", (), {"layers": [None] * num_layers})()

    def execute_model(self, scheduler_output, intermediate_tensors=None):
        self._executed_steps += 1
        # Simulate _update_states: append one new block per scheduled token
        # chunk for running requests.
        cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
        if cached is not None and cached.req_ids:
            for req_id in cached.req_ids:
                idx = self.input_batch.req_id_to_index.get(req_id)
                if idx is None:
                    continue  # tolerate unknown req ids (defensive)
                for table in self.input_batch.block_table.block_tables:
                    n = int(table.num_blocks_per_row[idx])
                    if n < table.max_num_blocks_per_req:
                        table.append_row([self._next_block_id()], idx)
        # Track nct growth for requests.
        for req_id in self.input_batch.req_id_to_index:
            req = self.requests.get(req_id)
            if req is not None:
                req.num_computed_tokens += 1
        return None  # async scheduling path: output comes from sample_tokens

    def _next_block_id(self) -> int:
        return int(self._executed_steps * 1000 + len(self.input_batch.req_id_to_index))

    def sample_tokens(self, *args, **kwargs):
        out = type("Out", (), {})()
        return out


def _seed_kv_cache(runner: FakeBaseRunner, tables: list[FakeBlockTable], num_heads: int = 4, head_dim: int = 32) -> None:
    """Create a small fake physical KV tensor (CPU simulation only)."""
    max_blocks = max(t.max_num_blocks_per_req for t in tables)
    num_blocks = max_blocks + 16
    for layer in (0, runner._num_layers - 1):
        # Layout [num_blocks, block_size, num_kv_heads, head_dim]
        runner.kv_cache[f"layer_{layer}"] = torch.randn(
            num_blocks, tables[0].block_size, num_heads, head_dim, dtype=torch.float32
        )


def _make_scenario(
    press_name: str,
    ratio: float,
    req_ids: list[str],
    prompt_lens: list[int],
    block_size: int = 16,
    num_groups: int = 1,
    max_blocks_per_req: int = 4096,
):
    cfg = KVPressAscendConfig.from_env()
    tables = [FakeBlockTable(block_size, len(req_ids), max_blocks_per_req) for _ in range(num_groups)]
    runner = FakeBaseRunner(tables, req_ids)
    _seed_kv_cache(runner, tables)
    for req_id, plen in zip(req_ids, prompt_lens):
        runner.requests[req_id] = FakeRequest(req_id, plen)

    # Simulate the prefill: allocate ceil(plen/block_size) blocks per request.
    for i, (req_id, plen) in enumerate(zip(req_ids, prompt_lens)):
        n_blocks = (plen + block_size - 1) // block_size
        for gid in range(num_groups):
            block_ids = list(range(i * 1000 + gid * 100000 + 1, i * 1000 + gid * 100000 + 1 + n_blocks))
            tables[gid].add_row(block_ids, i)

    proxy = KVPressModelRunner(runner, cfg)
    # Provide per-token scores (hidden-similarity proxy) for scoring presses.
    for i, (req_id, plen) in enumerate(zip(req_ids, prompt_lens)):
        state = proxy.state_store.ensure(req_id, prefill_len=plen)
        state.layer_scores[7] = torch.linspace(0.2, 1.0, plen).tolist()
        state.layer_scores[15] = torch.linspace(0.8, 0.1, plen).tolist()
        state.scored_tokens = plen
    return cfg, runner, proxy, tables


def _simulate_once(press_name: str, ratio: float) -> dict:
    print("=" * 100)
    print(f"[simulate] scenario press={press_name} ratio={ratio}")
    print("=" * 100)
    req_ids = ["req-A", "req-B"]
    prompt_lens = [2048, 4096]
    cfg, runner, proxy, tables = _make_scenario(press_name, ratio, req_ids, prompt_lens)

    # Step 1: prefill step (new reqs registered; compression waits for nct).
    out1 = FakeSchedulerOutput(new=req_ids, cached=[])
    proxy.execute_model(out1)

    # Step 2..3: decode steps; nct catches up to prefill_len -> compression fires.
    for step in range(2, 6):
        cached = [(req_id, min(plen, 500 + step * 1000)) for req_id, plen in zip(req_ids, prompt_lens)]
        out = FakeSchedulerOutput(cached=cached, new=[], finished=[])
        output = proxy.execute_model(out)
        # Collect events attached to the output (async path attaches on
        # sample_tokens; here execute_model returned None, events stay pending
        # until sample_tokens).
        if output is not None:
            events = read_events(output)
            if events:
                return _finish(events, proxy, runner, tables)

    # sample_tokens attaches the pending events (async path).
    sample_out = proxy.sample_tokens()
    events = read_events(sample_out)
    if not events:
        events = list(proxy._pending_events)
    return _finish(events, proxy, runner, tables)


def _finish(events, proxy, runner, tables):
    # Scheduler-side: consume events and free blocks.  The scheduler's
    # req_to_blocks still reflects the pre-compression rows (the worker
    # rewrite is not visible to the engine-core process), so seed it from the
    # event payloads.
    managers = [FakeSingleTypeManager(gid, FakeBlockPool(100000), tables[gid].block_size) for gid in range(len(tables))]
    for event in events:
        req_id = event.get("req_id")
        for group in event.get("groups", []):
            gid = group.get("gid")
            before = group.get("block_ids_before", [])
            managers[gid].req_to_blocks[req_id] = [
                type("B", (), {"block_id": b, "block_hash": f"h{b}"})()
                for b in before
            ]
            managers[gid].num_cached_block[req_id] = len(before)
    scheduler = FakeScheduler(managers)
    freed = apply_compression_events(scheduler, events)
    print(f"[simulate] scheduler freed {freed} blocks")
    return {
        "events": events,
        "freed": freed,
        "managers": managers,
    }


def _run_self_suite() -> int:
    """Self-check CLI (skill §2.4): run this package's own offline tests.

    Usage: ``python -m kvpress_ascend.simulate --suite`` — executes every
    ``tests/test_*.py`` with its plain-python ``__main__`` runner; no pytest
    dependency.
    """
    import runpy  # noqa: PLC0415

    pkg_root = Path(__file__).resolve().parents[2]  # kvpress-ascend/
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
    os.environ.setdefault("KVPRESS_ASCEND_LOG", "1")
    os.environ.setdefault("KVPRESS_ASCEND_LOG_CORE", "1")
    os.environ.setdefault("kvpress", "1")
    press = os.environ.get("KVPRESS_ASCEND_PRESS", "SnapKV")
    ratio = float(os.environ.get("KVPRESS_ASCEND_RATIO", "0.5"))
    results = [_simulate_once(press, ratio)]
    core_lines = 0
    for events in (r["events"] for r in results):
        for e in events:
            print(f"[simulate] event req={e['req_id']} press={e['press']} "
                  f"reason={e['reason']} cache_len_after={e['cache_len_after']} "
                  f"core_params={e['core_params']}")
            core_lines += 1
    print("[simulate] done; verify the [kvpress-ascend][CORE] lines above "
          "appear once per compressed request per inference step.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
