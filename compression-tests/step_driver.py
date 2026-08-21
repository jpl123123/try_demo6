"""L2 step driver for the compression-ascend workbench (skill §4.4/§4.5).

Replicates vllm v1's per-step order with the REAL worker proxy in the loop:

    execute_model_pre   (pre-step layout snapshot: rows + written counts)
    -> proxy.execute_model (compression runs at the START of this call,
       anchored on the PRE-step rows — skill §4.4 anchor semantics; the fake
       base runner then appends the step's new blocks, as engine-core would)
    -> forward writes   (per scheduled token: KV written into the physical
       cache slot mapped from the block row + position, AND into a dense
       per-request reference — ground truth)
    -> num_computed advances LAST (sample_tokens timing)

Per-step invariants (skill §4.5; G29 — compare SETS, never order):

    I1  unpatched smoke: with compression off, visible set == all written
        tokens (naive reference — mock fidelity smoke, G24).
    I2  after compression: visible set == (tokens covered by the kept blocks
        from the pre-step snapshot) ∪ (tokens written since the snapshot).
    I3  latest data always visible: token (written-1) is visible.
    I4  no unwritten-block reads: every block in the row covers at least one
        written token (no fully-unwritten block). Dropped tokens are
        intentionally invisible — the row is NOT required to cover all
        written tokens after compression.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from kvpress_ascend.simulate.fake_objects import (
    FakeBlockTable,
    FakeRequest,
    FakeSchedulerOutput,
)
from kvpress_ascend.simulate.debug_runner import FakeBaseRunner


@dataclass
class RequestSim:
    req_id: str
    prefill_len: int
    written: int = 0
    # block_id -> token index at which the block was allocated (monotonic).
    blocks: dict[int, int] = field(default_factory=dict)


class L2StepDriver:
    """One-group L2 simulator: physical cache + per-request references."""

    def __init__(self, block_size: int = 16, heads: int = 4, dim: int = 32, max_blocks: int = 8192):
        self.block_size = block_size
        self.heads = heads
        self.dim = dim
        self.max_blocks = max_blocks
        # Physical cache [max_blocks, bs, heads, dim]; fake ids must fit (G24).
        self.physical = torch.zeros(max_blocks, block_size, heads, dim)
        self.ref_k: dict[str, list[torch.Tensor]] = {}
        self.ref_v: dict[str, list[torch.Tensor]] = {}
        self.reqs: dict[str, RequestSim] = {}
        self.step = 0
        self._observed_max_block = -1

    # -- setup ---------------------------------------------------------------

    def add_request(self, req_id: str, prefill_len: int) -> None:
        self.reqs[req_id] = RequestSim(req_id=req_id, prefill_len=prefill_len)
        self.ref_k[req_id] = []
        self.ref_v[req_id] = []

    def make_runner_and_tables(self, req_ids: list[str]):
        tables = [FakeBlockTable(self.block_size, len(req_ids), self.max_blocks)]
        runner = FakeBaseRunner(tables, req_ids)
        for req_id in req_ids:
            runner.requests[req_id] = FakeRequest(req_id, self.reqs[req_id].prefill_len)
        return runner, tables

    # -- per-step drive ---------------------------------------------------------

    def pre_snapshot(self, runner: Any) -> dict[str, dict[str, Any]]:
        """Pre-step layout snapshot (rows + written counts)."""
        table = runner.input_batch.block_table.block_tables[0]
        snap: dict[str, dict[str, Any]] = {}
        for req_id, idx in runner.input_batch.req_id_to_index.items():
            snap[req_id] = {"row": list(table.row(idx)), "written": self.reqs[req_id].written}
        return snap

    def run_step(self, proxy: Any, runner: Any, scheduler_output: Any,
                 scheduled: dict[str, int]) -> list[dict[str, Any]]:
        """Drive one step; returns the compression events produced.

        ``scheduled`` maps req_id -> tokens to write this step (prompt tokens
        for new requests, decode tokens for cached ones).
        """
        self.step += 1
        pre = self.pre_snapshot(runner)
        proxy.execute_model(scheduler_output)
        events = list(proxy._pending_events)
        proxy._pending_events = []
        table = runner.input_batch.block_table.block_tables[0]

        for req_id, tokens in scheduled.items():
            sim = self.reqs[req_id]
            idx = runner.input_batch.req_id_to_index[req_id]
            row = list(table.row(idx))
            # Register blocks that appeared since the pre-step snapshot.
            pre_row = set(pre[req_id]["row"])
            for block_id in row:
                if block_id not in pre_row and block_id not in sim.blocks:
                    sim.blocks[block_id] = sim.written
                    self._observe_block(block_id)
            self._write_tokens(req_id, tokens)
        return events

    def _observe_block(self, block_id: int) -> None:
        if block_id >= self.max_blocks:
            raise RuntimeError(
                f"fake physical block id {block_id} exceeds cache size {self.max_blocks} (G24)"
            )
        if block_id > self._observed_max_block:
            self._observed_max_block = block_id

    def _write_tokens(self, req_id: str, count: int) -> None:
        sim = self.reqs[req_id]
        for _ in range(count):
            k = torch.randn(self.heads, self.dim)
            v = torch.randn(self.heads, self.dim)
            self.ref_k[req_id].append(k)
            self.ref_v[req_id].append(v)
            token_idx = sim.written
            # Block containing this token: largest allocated start <= token.
            block_id = max(
                (b for b, start in sim.blocks.items() if start <= token_idx),
                key=lambda b: sim.blocks[b],
            )
            self.physical[block_id, token_idx - sim.blocks[block_id]] = k
            sim.written += 1

    # -- visibility / reference --------------------------------------------------

    def current_row(self, runner: Any, req_id: str) -> list[int]:
        idx = runner.input_batch.req_id_to_index[req_id]
        return list(runner.input_batch.block_table.block_tables[0].row(idx))

    def visible_tokens(self, req_id: str, row: list[int]) -> set[int]:
        """Token indices visible through the row (SET semantics)."""
        sim = self.reqs[req_id]
        visible: set[int] = set()
        for block_id in row:
            start = sim.blocks[block_id]
            for t in range(start, min(start + self.block_size, sim.written)):
                visible.add(t)
        return visible

    def reference_tokens(self, req_id: str, pre: dict[str, dict[str, Any]],
                         kept_blocks: list[int]) -> set[int]:
        """Reference: tokens of the kept blocks (from the pre-step snapshot)
        plus every token written since that snapshot."""
        sim = self.reqs[req_id]
        snapshot_written = pre[req_id]["written"]
        ref: set[int] = set()
        for block_id in kept_blocks:
            start = sim.blocks[block_id]
            for t in range(start, min(start + self.block_size, sim.written)):
                ref.add(t)
        for t in range(snapshot_written, sim.written):
            ref.add(t)
        return ref

    # -- invariants (skill §4.5) ---------------------------------------------------

    def check_unpatched_smoke(self, runner: Any, req_ids: list[str]) -> None:
        """I1: with compression off, the row shows every written token."""
        for req_id in req_ids:
            row = self.current_row(runner, req_id)
            visible = self.visible_tokens(req_id, row)
            assert visible == set(range(self.reqs[req_id].written)), (
                f"I1 unpatched smoke failed for {req_id}: "
                f"visible={sorted(visible)[:5]}... written={self.reqs[req_id].written}"
            )

    def check_compressed_invariants(self, runner: Any, req_id: str, pre: dict[str, dict[str, Any]],
                                    events: list[dict[str, Any]]) -> None:
        """I2/I3/I4 after one compression event for ``req_id``."""
        event = next((e for e in events if e.get("req_id") == req_id), None)
        if event is None:
            return  # this request was not compressed this step
        groups = event.get("groups") or []
        if not groups:
            return
        kept = groups[0]["block_ids_after"]
        row = self.current_row(runner, req_id)
        visible = self.visible_tokens(req_id, row)
        reference = self.reference_tokens(req_id, pre, kept)
        assert visible == reference, (
            f"I2 failed for {req_id}: visible={sorted(visible)[:8]}... "
            f"reference={sorted(reference)[:8]}..."
        )
        sim = self.reqs[req_id]
        assert sim.written - 1 in visible, f"I3 latest token not visible for {req_id}"
        # I4: every block in the row covers at least one written token.
        for block_id in row:
            start = sim.blocks[block_id]
            assert start < sim.written, f"I4 unwritten block {block_id} in row of {req_id}"


def make_prefill_step(req_ids: list[str], prefill_lens: dict[str, int]) -> FakeSchedulerOutput:
    return FakeSchedulerOutput(new=list(req_ids), cached=[])


def make_decode_step(items: list[tuple[str, int]]) -> FakeSchedulerOutput:
    return FakeSchedulerOutput(cached=items, new=[])
