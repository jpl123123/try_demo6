# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-process drop events (same transport as kvpress-ascend)."""

from __future__ import annotations

from typing import Any


class SqueezeEventBag:
    __slots__ = ("events",)

    def __init__(self, events):
        self.events = list(events)

    def __reduce__(self):
        return (SqueezeEventBag, (list(self.events),))

    def __getstate__(self):
        return {"events": list(self.events)}

    def __setstate__(self, state):
        self.events = list(state.get("events", []))


def build_drop_event(
    *,
    req_id: str,
    step: int,
    status: str,
    reason: str,
    stage: str,
    core_params: str,
    cache_len_after: int,
    retained_cache_len: int,
    prefill_len: int,
    num_computed_tokens: int,
    groups: list[dict[str, Any]],
    stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "status": status,
        "req_id": str(req_id),
        "step": int(step),
        "stage": str(stage),
        "core_params": str(core_params),
        "reason": str(reason),
        "cache_len_after": int(cache_len_after),
        "retained_cache_len": int(retained_cache_len),
        "prefill_len": int(prefill_len),
        "num_computed_tokens": int(num_computed_tokens),
        "groups": list(groups),
        "stats": dict(stats or {}),
    }


def attach_events(output: Any, events: list[dict[str, Any]]) -> tuple[Any, bool]:
    if output is None or not events:
        return output, False
    try:
        target = output
        if not hasattr(target, "kv_connector_output"):
            for attr_name in ("model_runner_output", "_model_runner_output"):
                candidate = getattr(target, attr_name, None)
                if candidate is not None and hasattr(candidate, "kv_connector_output"):
                    target = candidate
                    break
        kco = getattr(target, "kv_connector_output", None)
        if kco is None:
            from vllm.v1.outputs import KVConnectorOutput  # noqa: PLC0415

            kco = KVConnectorOutput()
            setattr(target, "kv_connector_output", kco)
        kco.kv_cache_events = SqueezeEventBag(events)
        return output, True
    except Exception:
        pass
    try:
        setattr(output, "squeeze_ascend_events", list(events))
        return output, True
    except Exception:
        return output, False


def read_events(model_runner_output: Any, scheduler_output: Any = None) -> list[dict[str, Any]]:
    if model_runner_output is not None:
        try:
            kco = getattr(model_runner_output, "kv_connector_output", None)
            if kco is None:
                inner = getattr(model_runner_output, "model_runner_output", None)
                kco = getattr(inner, "kv_connector_output", None) if inner is not None else None
            bag = getattr(kco, "kv_cache_events", None)
            events = getattr(bag, "events", None)
            if isinstance(events, list):
                return events
        except Exception:
            pass
        try:
            events = getattr(model_runner_output, "squeeze_ascend_events", None)
            if isinstance(events, list):
                return events
        except Exception:
            pass
    if scheduler_output is not None:
        try:
            events = getattr(scheduler_output, "squeeze_ascend_events", None)
            if isinstance(events, list):
                return events
        except Exception:
            pass
    return []
