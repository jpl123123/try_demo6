# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Hidden-state similarity hooks (SqueezeAttention calibration signal).

Port of the original ``hidd_data[idx] = cosine_similarity(vec1, vec2)``
computed between the input and the output of each attention layer.

vLLM specifics:
- the model forward consumes a flattened batch token tensor; per-request
  token ranges are given by ``input_batch.query_start_loc``;
- hooks only run in eager mode (during prefill with ``enforce_eager`` /
  ``FULL_DECODE_ONLY`` cudagraph the prefill is eager), so the scorer is
  armed only while a prefill step is executing;
- the scorer keeps the buffers of the *last* prefill step; the runner proxy
  slices them into per-request state after each prefill step (accumulating
  across chunked-prefill chunks).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from squeezeattention_ascend.logging_control import warn


def _first_tensor(args, kwargs, name: str):
    if name in kwargs:
        return kwargs[name]
    if args:
        return args[0]
    return None


class HiddenSimilarityScorer:
    def __init__(self, model: Any, num_layers: int):
        self.model = model
        self.num_layers = num_layers
        self.active = False
        self.buffers: dict[int, list[float]] = {}
        self.req_order: list[str] = []
        self._hooks: list[Any] = []
        self._installed = False

    def install(self) -> bool:
        if self._installed:
            return True
        layers = self._resolve_layers()
        if not layers:
            warn("hidden-similarity hooks: no layers found; calibration will be uniform")
            return False
        for idx, layer in enumerate(layers):
            attn = getattr(layer, "self_attn", None)
            if attn is None:
                attn = getattr(layer, "attention", None)
            if attn is None:
                continue
            try:
                handle = attn.register_forward_hook(self._make_hook(idx))
                self._hooks.append(handle)
            except Exception:
                continue
        self._installed = bool(self._hooks)
        return self._installed

    def _resolve_layers(self) -> list[Any]:
        roots = [
            self.model,
            getattr(self.model, "model", None),
            getattr(self.model, "transformer", None),
            getattr(self.model, "decoder", None),
        ]
        for root in roots:
            if root is None:
                continue
            for attr in ("layers", "h", "blocks"):
                layers = getattr(root, attr, None)
                if layers is None:
                    continue
                try:
                    as_list = list(layers)
                except Exception:
                    as_list = []
                if as_list:
                    return as_list
        return []

    def _make_hook(self, layer_idx: int):
        def hook(module, args, output):
            if not self.active:
                return None
            hidden = _first_tensor(args, {}, "hidden_states")
            if hidden is None and args:
                hidden = args[0]
            out = output
            if isinstance(out, (tuple, list)):
                out = out[0] if out else None
            if hidden is None or out is None:
                return None
            try:
                h = hidden.float().reshape(hidden.shape[0], -1)
                o = out.float().reshape(out.shape[0], -1)
                sims = F.cosine_similarity(h, o, dim=-1)
                vals = [float(v) for v in sims.tolist()]
                if layer_idx not in self.buffers:
                    self.buffers[layer_idx] = []
                # Keep the last prefill step only.
                self.buffers[layer_idx] = vals
            except Exception:
                return None
            return None

        return hook

    def arm(self, req_order: list[str]) -> None:
        self.active = True
        self.buffers = {}
        self.req_order = list(req_order)

    def disarm(self) -> None:
        self.active = False

    def slice_into(self, state_store, input_batch) -> bool:
        """Slice the last prefill step's scores into per-request state.

        ``input_batch.query_start_loc`` gives the flattened token ranges of
        the batch; the request at row index ``i`` covers tokens
        ``[qsl[i], qsl[i+1])``.
        """
        if not self.buffers:
            return False
        qsl = getattr(input_batch, "query_start_loc", None)
        if qsl is None:
            return False
        try:
            qs = [int(v) for v in qsl]
        except Exception:
            return False
        req_id_to_index = getattr(input_batch, "req_id_to_index", None)
        ok = False
        for req_id in self.req_order:
            state = state_store.get(req_id)
            if state is None:
                continue
            if isinstance(req_id_to_index, dict) and req_id in req_id_to_index:
                idx = req_id_to_index[req_id]
            else:
                try:
                    idx = self.req_order.index(req_id)
                except ValueError:
                    continue
            start = qs[idx] if idx < len(qs) else 0
            end = qs[idx + 1] if idx + 1 < len(qs) else None
            for layer_idx, values in self.buffers.items():
                chunk = values[start:end]
                if not chunk:
                    continue
                state.layer_scores.setdefault(layer_idx, []).extend(chunk)
                ok = True
        return ok

    def uninstall(self) -> None:
        for handle in self._hooks:
            try:
                handle.remove()
            except Exception:
                pass
        self._hooks = []
        self._installed = False
