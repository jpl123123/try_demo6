"""compression-ascend-tests: pytest plugin for kvpress-ascend & SqueezeAttention-ascend.

A systematic, fault-injection test plugin targeting vllm-ascend v0.23.0
integration:

- ``runtime_errors`` marker: presses with invalid parameters, block-table
  rewrite failures, event-transport loss/pickle, KV-layout inference
  failures, KMeans calibration degeneracy, hook failures — each core failure
  must degrade gracefully (fallback path + log) or raise the documented
  error, never crash the host loop.
- ``scheduling`` marker: prefill-boundary detection (incl. chunked prefill),
  decode interval drops, multi-request batches, multi-group (MTP) block
  sizes, scheduler-side block freeing, prefix-cache eviction, and the
  "new blocks appended after the hook" race.

The tests import the REAL cores from ``kvpress_ascend`` and
``squeezeattention_ascend`` and drive them over fake vLLM objects, so the
plugin runs on any CPU machine (no vllm, no NPU).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_packages_importable() -> None:
    """Make the two sibling packages importable when not pip-installed."""
    for pkg in ("kvpress_ascend", "squeezeattention_ascend"):
        try:
            __import__(pkg)
        except ImportError:
            for candidate in (_REPO_ROOT / "kvpress-ascend", _REPO_ROOT / "SqueezeAttention-ascend"):
                if (candidate / pkg).is_dir():
                    sys.path.insert(0, str(candidate))
                    break
            else:
                raise ImportError(
                    f"{pkg} is neither installed nor found under {_REPO_ROOT}"
                )


_ensure_packages_importable()

import kvpress_ascend  # noqa: E402
import squeezeattention_ascend  # noqa: E402
from kvpress_ascend.core import block_selection, events as kvpress_events, kv_readers  # noqa: E402
from kvpress_ascend.presses import build_press  # noqa: E402
from squeezeattention_ascend.core import calibration as sqz_calibration, drop as sqz_drop  # noqa: E402


def pytest_configure(config: pytest.Config) -> None:
    """Register the suite's markers (``-m runtime_errors`` / ``-m scheduling``)."""
    config.addinivalue_line("markers", "runtime_errors: compression core failure modes must degrade gracefully")
    config.addinivalue_line("markers", "scheduling: prefill/decode scheduling, block lifecycle, races")


# ---------------------------------------------------------------------------
# fault-injection fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def press_factory():
    """Build a press from the registry with env overrides (isolated per test)."""
    import os

    def _make(name: str, **env):
        saved = {key: os.environ.get(key) for key in env}
        os.environ.update({key: str(value) for key, value in env.items()})
        try:
            return build_press(name)
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    return _make


@pytest.fixture
def fake_tables():
    """A standard single-group table pair (worker + scheduler side)."""
    from kvpress_ascend.simulate.fake_objects import FakeBlockTable

    def _make(num_reqs: int = 2, block_size: int = 16, max_blocks: int = 4096):
        return [FakeBlockTable(block_size, num_reqs, max_blocks)]

    return _make


@pytest.fixture
def faulty_block_table():
    """Parametrized block-table faults: returns a table whose internals break in one way."""
    from kvpress_ascend.simulate.fake_objects import FakeBlockTable

    class Faulty(FakeBlockTable):
        def __init__(self, mode: str, **kwargs):
            super().__init__(**kwargs)
            self.mode = mode

        def add_row(self, block_ids, row_idx):
            if self.mode == "add_row_raises":
                raise RuntimeError("simulated add_row failure")
            if self.mode == "count_missing":
                super().add_row(block_ids, row_idx)
                del self.num_blocks_per_row  # breaks only the count-set step
                return
            return super().add_row(block_ids, row_idx)

    def _make(mode: str, block_size: int = 16, num_reqs: int = 2):
        table = Faulty(mode, block_size=block_size, max_num_reqs=num_reqs, max_blocks_per_req=128)
        if mode == "np_missing":
            table.block_table = None
        if mode == "buffer_short":
            table.block_table.np = table.block_table.np[:, :4]
        if mode == "row_prefilled":
            table.add_row(list(range(1, 9)), 0)
        return table

    return _make


@pytest.fixture
def faulty_kv_cache():
    """Parametrized KV-tensor layout faults for the kv_readers path."""
    import numpy as np
    import torch

    def _make(mode: str):
        if mode == "4d":  # canonical [blocks, bs, heads, dim]
            return torch.randn(64, 16, 8, 32)
        if mode == "5d_nz":  # NZ layout [blocks, bs, heads, dim_o, dim_i]
            return torch.randn(64, 16, 8, 8, 4)
        if mode == "3d_flat":  # flattened single-head
            return torch.randn(64, 16, 256)
        if mode == "2d":  # unknown layout
            return torch.randn(64, 16)
        if mode == "empty":
            return torch.zeros(0, 16, 8, 32)
        if mode == "non_tensor":
            return np.zeros((64, 16, 8, 32), dtype=np.float32)
        raise ValueError(mode)

    return _make


@pytest.fixture
def event_bus():
    """The picklable event bag + attach/read round trip."""
    return kvpress_events


# ---------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------

def make_group_payload(gid: int, before: list[int], after: list[int], block_size: int = 16) -> dict:
    return {"gid": gid, "block_size": block_size, "block_ids_before": list(before), "block_ids_after": list(after)}


def fake_blocks(block_ids):
    return [type("B", (), {"block_id": b, "block_hash": f"h{b}"})() for b in block_ids]


def build_applied_event(req_id: str, groups: list[dict], **extra) -> dict:
    event = {
        "status": "applied",
        "req_id": req_id,
        "step": 1,
        "groups": groups,
        "cache_len_after": sum(len(g["block_ids_after"]) * g["block_size"] for g in groups),
        "retained_cache_len": sum(len(g["block_ids_after"]) * g["block_size"] for g in groups),
        "prefill_len": 2048,
        "num_computed_tokens": 2048,
    }
    event.update(extra)
    return event
