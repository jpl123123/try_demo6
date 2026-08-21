"""Runtime-error coverage: SqueezeAttention calibration degeneracy.

KMeans over degenerate inputs (single value, fewer layers than clusters, no
scores at all) must degrade to uniform windows — never raise — and the
total-budget invariant must hold in every outcome.

Fidelity: L0 (skill §4.2).
"""

from __future__ import annotations

import math

import pytest

from squeezeattention_ascend.core.calibration import (
    calibrate_windows,
    cluster_layers,
    compute_layer_windows,
    global_window,
    layer_mean_scores,
)


@pytest.mark.runtime_errors
class TestCalibrationErrors:
    def test_empty_layer_scores(self):
        result = calibrate_windows([], 0, 0.21, 0.08, 2048)
        assert result["windows"] == []
        assert result["global_window"] == 0

    def test_no_sklearn_single_value_uniform(self):
        # All layers identical → single cluster → uniform windows.
        scores = [[0.5] * 100] * 12
        result = calibrate_windows(scores, 12, 0.21, 0.08, 2048, n_clusters=3)
        assert len(set(result["windows"])) == 1
        assert result["windows"][0] == round(0.21 * 2048)

    def test_fewer_layers_than_clusters(self):
        scores = [[0.1] * 50, [0.9] * 50]
        result = calibrate_windows(scores, 2, 0.21, 0.08, 1024, n_clusters=3)
        assert len(result["windows"]) == 2
        # Budget conserved: mean of windows ≈ ini_size * prompt_len.
        assert abs(sum(result["windows"]) / 2 - 0.21 * 1024) <= 2

    def test_negative_similarities(self):
        scores = [[-0.9] * 100] * 6 + [[0.9] * 100] * 6
        result = calibrate_windows(scores, 12, 0.21, 0.08, 2048)
        assert all(0 < w <= 2048 for w in result["windows"])

    def test_nan_scores_do_not_crash(self):
        scores = [[float("nan")] * 10] * 4
        result = calibrate_windows(scores, 4, 0.21, 0.08, 100)
        assert len(result["windows"]) == 4

    def test_budget_conserved_with_clusters(self):
        scores = [[0.1] * 100] * 6 + [[0.5] * 100] * 6 + [[0.9] * 100] * 6
        result = calibrate_windows(scores, 18, 0.21, 0.08, 2048, n_clusters=3)
        total = sum(result["windows"])
        target = 18 * round(0.21 * 2048)
        assert abs(total - target) <= 18

    def test_layer_mean_scores_empty_layers(self):
        means = layer_mean_scores([[], [1.0, 2.0], []])
        assert means == [0.0, 1.5, 0.0]

    def test_cluster_layers_degenerate(self):
        labels, centers = cluster_layers([0.5] * 8, n_clusters=3)
        assert len(labels) == 8
        assert len(centers) == 1

    def test_global_window_rounding(self):
        assert global_window([1, 2, 3]) == 2
        assert global_window([]) == 0

    def test_compute_layer_windows_zero_prompt(self):
        assert compute_layer_windows([0] * 4, [1.0], 4, 0.21, 0.08, 0) == [0] * 4
