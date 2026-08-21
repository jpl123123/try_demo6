# SPDX-FileCopyrightText: Copyright (c) 2025 SqueezeAttention-ascend contributors
# SPDX-License-Identifier: Apache-2.0
"""Per-layer window calibration — faithful port of SqueezeAttention's KMeans stage.

Original (``utils_hh/modify_llama_drop.py``):

1. during prefill each layer records per-token importance
   ``hidd_data[idx] = cosine_similarity(hidden_in, hidden_out)`` of the
   attention layer;
2. ``hidd_data = mean over tokens`` per layer, then ``KMeans(n_clusters=3)``
   on the per-layer means;
3. cluster centers sorted ascending; the class with the *highest* mean
   similarity (class 3) gets the smallest budget (``percent * prompt_len``),
   the other two classes get ``a * prompt_len`` where
   ``a = (L * ini_size - |class3| * percent) / |class1 ∪ class2|``, which
   conserves the total budget ``L * ini_size * prompt_len``.

This module implements the same math in pure numpy/sklearn and can run on the
CPU (simulation) or on the worker (real run).
"""

from __future__ import annotations

from typing import Any

try:
    import numpy as np
    from sklearn.cluster import KMeans
except Exception:  # pragma: no cover - degrade to uniform windows
    np = None
    KMeans = None


def _np() -> Any:
    if np is None:
        raise RuntimeError("numpy is required for SqueezeAttention calibration")
    return np


def layer_mean_scores(layer_scores: list[list[float]]) -> list[float]:
    """Mean per-token cosine similarity per layer (the ``hidd_data`` values).

    Non-finite means (NaN/Inf from a degenerate forward) are replaced with
    ``0.0`` so KMeans never receives NaN input.
    """
    import math

    means: list[float] = []
    for scores in layer_scores:
        if not scores:
            means.append(0.0)
            continue
        mean = sum(float(s) for s in scores) / len(scores)
        means.append(mean if math.isfinite(mean) else 0.0)
    return means


def cluster_layers(means: list[float], n_clusters: int = 3) -> tuple[list[int], list[float]]:
    """KMeans over per-layer means.

    Returns ``(labels, centers)`` with labels[i] in ``[0, n_clusters)``.
    Degrades to a single class (all zeros) when sklearn is unavailable or the
    input is degenerate.
    """
    n = len(means)
    if n == 0:
        return [], []
    np_ = _np()
    if KMeans is None or n < n_clusters or len(set(means)) < 2:
        return [0] * n, [float(np_.mean(means))]
    x = np_.asarray(means, dtype=np_.float64).reshape(-1, 1)
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(x)
    labels = [int(v) for v in kmeans.labels_]
    centers = [float(v) for v in kmeans.cluster_centers_.flatten()]
    return labels, centers


def compute_layer_windows(
    labels: list[int],
    centers: list[float],
    num_layers: int,
    ini_size: float,
    percent: float,
    prompt_len: int,
) -> list[int]:
    """Per-layer KV budgets (tokens) exactly as the original SqueezeAttention.

    Parameters
    ----------
    labels : list[int]
        KMeans cluster label per layer.
    centers : list[float]
        Cluster centers (mean similarity per cluster).
    num_layers : int
        Total number of transformer layers.
    ini_size : float
        Initial per-layer budget ratio (``--ini_size``).
    percent : float
        Class-3 budget ratio (``--KV_class3``).
    prompt_len : int
        Prompt length in tokens.

    Returns
    -------
    list[int]
        ``sliding_windows[l]`` = tokens kept by layer ``l``.
    """
    np_ = _np()
    if num_layers <= 0 or prompt_len <= 0:
        return [0] * num_layers
    if not labels or len(labels) != num_layers:
        return [int(round(ini_size * prompt_len))] * num_layers

    sorted_labels = list(np_.argsort(np_.asarray(centers, dtype=np_.float64)))
    if len(sorted_labels) < 3:
        # Degenerate clustering: uniform budget.
        return [int(round(ini_size * prompt_len))] * num_layers

    class1_idx = sorted_labels[0]
    class2_idx = sorted_labels[1]
    class3_idx = sorted_labels[2]

    class1_indices = [i for i, lab in enumerate(labels) if lab == class1_idx]
    class2_indices = [i for i, lab in enumerate(labels) if lab == class2_idx]
    class3_indices = [i for i, lab in enumerate(labels) if lab == class3_idx]

    len_a = len(class1_indices) + len(class2_indices)
    if len_a == 0:
        return [int(round(percent * prompt_len))] * num_layers

    a = (num_layers * ini_size - len(class3_indices) * percent) / len_a
    windows: list[int] = []
    for i in range(num_layers):
        if i in class3_indices:
            windows.append(int(round(percent * prompt_len)))
        else:
            windows.append(int(round(a * prompt_len)))
    return windows


def global_window(windows: list[int]) -> int:
    """Effective window for vLLM's shared block table.

    vLLM uses one block table per KV group shared by all layers, so the
    per-layer windows cannot be physically different.  The total-budget
    invariant of SqueezeAttention (total KV before == total KV after) is
    preserved by using the mean of the per-layer windows.
    """
    if not windows:
        return 0
    return int(round(sum(windows) / len(windows)))


def calibrate_windows(
    layer_scores: list[list[float]],
    num_layers: int,
    ini_size: float,
    percent: float,
    prompt_len: int,
    n_clusters: int = 3,
) -> dict[str, Any]:
    """Full calibration pipeline: means -> KMeans -> per-layer windows.

    Returns a dict with the intermediate values needed for the core log.
    """
    means = layer_mean_scores(layer_scores)
    labels, centers = cluster_layers(means, n_clusters=n_clusters)
    windows = compute_layer_windows(
        labels, centers, num_layers, ini_size, percent, prompt_len
    )
    return {
        "means": means,
        "labels": labels,
        "centers": centers,
        "windows": windows,
        "global_window": global_window(windows),
    }
