# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Base press for vLLM block-space KV cache compression.

This is the vllm-ascend translation of ``kvpress.presses.base_press.BasePress``.

Original kvpress mechanism:
    - a ``@dataclass`` press with ``compress(module, hidden_states, keys,
      values, attentions, kwargs) -> (keys, values)`` that is invoked by a
      forward hook after each attention layer during prefill and truncates the
      dense per-layer transformers cache.

vLLM mechanism (this package):
    - the cache is paged and shared by all layers of a KV group, so the press
      instead receives a :class:`PressInput` describing the request's block
      table row and returns a :class:`PressResult` with the kept block ids.
    - the worker integration runs the press at the prefill boundary and
      rewrites the block table; the scheduler frees the removed blocks.

Every press logs ``[kvpress-ascend][CORE]`` with its core parameters whenever
the logging switch (``KVPRESS_ASCEND_LOG`` / ``KVPRESS_ASCEND_LOG_CORE``) is
on, so each inference can be verified to have entered the tool's core code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from kvpress_ascend.logging_control import core_log
from kvpress_ascend.envs import core_logging_enabled


@dataclass
class PressInput:
    """Everything a press needs to decide which blocks to keep.

    Attributes
    ----------
    req_id : str
        Request identifier.
    block_ids : list[int]
        Physical block ids currently assigned to the request (one KV group).
    block_size : int
        Logical block size (tokens per block) of this KV group.
    total_tokens : int
        Logical number of tokens currently stored in the cache for this
        request (i.e. ``len(block_ids) * block_size``).
    prefill_len : int
        Prompt length of the request.
    layer_idx : int | None
        Layer index when the press runs per layer (eager prefill hooks);
        ``None`` at the prefill-boundary/block-table level.
    num_layers : int
        Total number of transformer layers.
    scores : list[float] | None
        Per-token importance scores if a scoring signal was collected.
    hidden_states : Any
        Buffered per-token hidden-state similarity samples (prefill hooks).
    dense_keys : Any
        Dense gathered keys for the request (Knorm-style presses).
    dense_values : Any
        Dense gathered values for the request (TOVA-style presses).
    kwargs : dict
        Free-form context from the integration layer.
    """

    req_id: str
    block_ids: list[int]
    block_size: int
    total_tokens: int
    prefill_len: int = 0
    layer_idx: int | None = None
    num_layers: int = 1
    scores: list[float] | None = None
    hidden_states: Any = None
    dense_keys: Any = None
    dense_values: Any = None
    kwargs: dict = field(default_factory=dict)


@dataclass
class PressResult:
    """Outcome of a press.

    Attributes
    ----------
    kept_block_ids : list[int]
        Physical block ids to keep, in original order.
    kept_tokens : int
        Number of tokens the kept blocks cover.
    stats : dict
        Free-form statistics (freed blocks, mean score, ...) logged and
        shipped to the scheduler inside the compression event.
    core_entered : bool
        Always True when this result was produced by the press core; used by
        the per-inference verification log.
    """

    kept_block_ids: list[int]
    kept_tokens: int
    stats: dict = field(default_factory=dict)
    core_entered: bool = True


class BasePress:
    """Base class for all kvpress-ascend presses."""

    name: str = "BasePress"

    def core_params(self) -> str:
        """Human-readable core parameters, logged on every core entry."""
        return ""

    def compress(self, p: PressInput) -> PressResult:
        raise NotImplementedError("compress must be implemented in subclass")

    # -- logging helper shared by all presses ---------------------------------
    def _log_core_entry(self, p: PressInput) -> None:
        if not core_logging_enabled():
            return
        core_log(
            "press=%s entered compress() req=%s layer=%s total_tokens=%d "
            "blocks=%d block_size=%d prefill_len=%d | %s",
            self.name,
            p.req_id,
            p.layer_idx if p.layer_idx is not None else "all",
            p.total_tokens,
            len(p.block_ids),
            p.block_size,
            p.prefill_len,
            self.core_params(),
        )
