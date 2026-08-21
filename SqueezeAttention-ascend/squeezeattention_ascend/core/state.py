# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-request state for SqueezeAttention-ascend.

A request passes through two stages:

1. **calibration** (end of eager prefill): per-layer per-token cosine
   similarity scores are collected by layer forward hooks; once prefill
   completes, KMeans-derived per-layer windows are computed and stored;
2. **decode drop**: periodically, the request's block-table row is truncated
   to sink + recent blocks based on the calibrated global window.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class SqueezeRequestState:
    req_id: str
    prefill_len: int = 0
    num_computed_tokens: int = 0
    calibrated: bool = False
    calibration_log: str = ""
    windows: list[int] = field(default_factory=list)
    global_window: int = 0
    labels: list[int] = field(default_factory=list)
    # layer_idx -> per-token cosine similarity (from eager prefill hooks)
    layer_scores: dict[int, list[float]] = field(default_factory=dict)
    dropped: bool = False
    last_drop_step: int = -1
    drop_count: int = 0
    compression_count: int = 0
    nct_at_compress: int = 0
    cache_len_after: int = 0

    def summary(self) -> str:
        return (
            f"req={self.req_id} prefill_len={self.prefill_len} "
            f"calibrated={self.calibrated} window={self.global_window} "
            f"drops={self.drop_count}"
        )


class SqueezeStateStore:
    def __init__(self) -> None:
        self._states: dict[str, SqueezeRequestState] = {}

    def ensure(self, req_id: str, prefill_len: int = 0) -> SqueezeRequestState:
        state = self._states.get(req_id)
        if state is None:
            state = SqueezeRequestState(req_id=req_id, prefill_len=prefill_len)
            self._states[req_id] = state
        return state

    def get(self, req_id: str):
        return self._states.get(req_id)

    def remove(self, req_id: str) -> None:
        self._states.pop(req_id, None)

    def cleanup_finished(self, finished_req_ids) -> None:
        for req_id in finished_req_ids or []:
            self.remove(req_id)

    def all(self) -> dict[str, SqueezeRequestState]:
        return dict(self._states)
