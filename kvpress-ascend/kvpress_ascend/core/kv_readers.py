# SPDX-FileCopyrightText: Copyright (c) 2025 kvpress-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Best-effort dense KV readers for scoring presses.

Fused attention kernels on Ascend do not expose per-token attention weights,
but scoring presses such as Knorm only need the *keys*: they read the paged
KV-cache tensor for a layer, gather the request's blocks into a dense tensor
``[num_blocks, block_size, num_kv_heads, head_dim]`` and score tokens.

The physical layout differs between SoCs / quantization modes, so the reader
normalizes defensively: it tries common layouts and falls back to a warning
+ zero scores (a press that receives no scores simply keeps the sink window).
"""

from __future__ import annotations

from typing import Any


def _try_layout_inference(tensor: Any) -> tuple[int, int, int, int] | None:
    """Return (blocks, block_size, num_kv_heads, head_dim) or None."""
    try:
        shape = tuple(int(s) for s in tensor.shape)
    except Exception:
        return None
    if len(shape) == 4:
        # [num_blocks, block_size, num_kv_heads, head_dim]
        return shape
    if len(shape) == 5:
        # NZ 5d: [num_blocks, block_size, num_kv_heads, head_dim_outer, head_dim_inner]
        b, bs, h, o, i = shape
        return (b, bs, h, o * i)
    if len(shape) == 3:
        # [num_blocks, block_size, head_dim] (single kv head flattened)
        b, bs, d = shape
        return (b, bs, 1, d)
    return None


def gather_dense_keys(
    kv_cache_tensor: Any,
    block_ids: list[int],
    block_size: int,
    device: str = "cpu",
) -> Any | None:
    """Gather the blocks of ``block_ids`` into a dense key tensor.

    Returns a torch tensor ``[num_blocks * block_size, num_kv_heads, head_dim]``
    or ``None`` if the layout cannot be handled.
    """
    import torch  # noqa: PLC0415

    if kv_cache_tensor is None or not block_ids:
        return None
    layout = _try_layout_inference(kv_cache_tensor)
    if layout is None:
        return None
    n_blocks_total, bs, num_kv_heads, head_dim = layout
    if bs != block_size:
        # Layout mismatch: try to re-read with the tensor's own block size.
        block_size = bs
    if any(b < 0 or b >= n_blocks_total for b in block_ids):
        return None
    try:
        blocks = kv_cache_tensor[block_ids]  # [k, bs, h, d] or 5d
        if blocks.dim() == 5:
            blocks = blocks.flatten(-2, -1)
        if blocks.dim() == 3:
            blocks = blocks.unsqueeze(2)
        dense = blocks.reshape(len(block_ids) * bs, num_kv_heads, head_dim)
        if dense.device.type != device and device == "cpu":
            dense = dense.cpu()
        return dense
    except Exception:
        return None


def key_norm_scores(dense_keys: Any) -> list[float] | None:
    """Per-token key-norm scores from a dense key tensor."""
    if dense_keys is None:
        return None
    try:
        norms = dense_keys.norm(dim=-1)  # [tokens, heads]
        scores = norms.mean(dim=-1)  # [tokens]
        return [float(v) for v in scores.tolist()]
    except Exception:
        return None


def value_norm_scores(dense_values: Any) -> list[float] | None:
    return key_norm_scores(dense_values)
