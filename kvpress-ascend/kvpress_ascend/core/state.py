# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-request runtime state for kvpress-ascend.

The worker process needs to remember, per request:
- the prefill length (number of prompt tokens),
- how many tokens are currently stored in the paged KV cache,
- whether the request was already compressed,
- the block table row index and the block ids observed at last compression,
- scoring state collected during eager prefill (hidden states / norms).

State objects must be picklable (they only travel inside the worker process,
but we keep them plain-dict friendly anyway).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RequestKVState:
    req_id: str
    prefill_len: int = 0
    num_computed_tokens: int = 0
    compressed: bool = False
    compression_count: int = 0
    last_compress_step: int = -1
    cache_len_after: int = 0
    nct_at_compress: int = 0
    # Per kv-group block ids at the time the last compression event was built.
    block_ids_before: dict[int, list[int]] = field(default_factory=dict)
    # Scoring buffers filled by eager-prefill layer hooks.
    layer_scores: dict[int, Any] = field(default_factory=dict)  # layer_idx -> tensor
    # Number of tokens the buffers cover (used to align with block table).
    scored_tokens: int = 0

    def summary(self) -> str:
        return (
            f"req={self.req_id} prefill_len={self.prefill_len} "
            f"nct={self.num_computed_tokens} compressed={self.compressed} "
            f"count={self.compression_count} cache_len_after={self.cache_len_after}"
        )


class RequestStateStore:
    """req_id -> RequestKVState registry with lifecycle helpers."""

    def __init__(self) -> None:
        self._states: dict[str, RequestKVState] = {}

    def ensure(self, req_id: str, prefill_len: int = 0) -> RequestKVState:
        state = self._states.get(req_id)
        if state is None:
            state = RequestKVState(req_id=req_id, prefill_len=prefill_len)
            self._states[req_id] = state
        else:
            if prefill_len > 0 and state.prefill_len == 0:
                state.prefill_len = prefill_len
        return state

    def get(self, req_id: str):
        return self._states.get(req_id)

    def remove(self, req_id: str) -> None:
        self._states.pop(req_id, None)

    def cleanup_finished(self, finished_req_ids) -> None:
        for req_id in finished_req_ids or []:
            self.remove(req_id)

    def update_computed(self, req_id: str, num_computed_tokens: int) -> None:
        state = self._states.get(req_id)
        if state is not None:
            state.num_computed_tokens = num_computed_tokens

    def register_new_requests(self, scheduled_new_reqs, prefill_len_resolver=None) -> None:
        for item in scheduled_new_reqs or []:
            req_id = getattr(item, "req_id", None)
            if req_id is None:
                continue
            prefill_len = 0
            if prefill_len_resolver is not None:
                prefill_len = prefill_len_resolver(item)
            self.ensure(str(req_id), prefill_len=prefill_len)

    def active_count(self) -> int:
        return len(self._states)

    def all(self) -> dict[str, RequestKVState]:
        return dict(self._states)
