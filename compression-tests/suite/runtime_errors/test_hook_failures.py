"""Runtime-error coverage: hidden-similarity hook failures.

The scorer must install only when attention modules exist, tolerate missing
models/layers, arm/disarm cleanly, and slice per-request scores without
crashing when the input batch lacks ``query_start_loc`` or a request is
unknown.

Fidelity: L1 (skill §4.2).
"""

from __future__ import annotations

import pytest
import torch

from squeezeattention_ascend.integration.layer_hooks import HiddenSimilarityScorer


def _model_with_layers(n: int):
    class Attn(torch.nn.Module):
        def forward(self, x):
            return x * 1.01

    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList()
    for _ in range(n):
        layer = torch.nn.Module()
        layer.self_attn = Attn()
        model.layers.append(layer)
    return model


@pytest.mark.runtime_errors
class TestHookFailures:
    def test_install_without_layers(self):
        model = torch.nn.Module()
        scorer = HiddenSimilarityScorer(model, 4)
        assert scorer.install() is False

    def test_install_without_attention_modules(self):
        model = torch.nn.Module()
        model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        scorer = HiddenSimilarityScorer(model, 2)
        assert scorer.install() is False

    def test_install_and_uninstall(self):
        scorer = HiddenSimilarityScorer(_model_with_layers(3), 3)
        assert scorer.install() is True
        scorer.uninstall()
        assert scorer._installed is False

    def test_slice_without_query_start_loc(self):
        scorer = HiddenSimilarityScorer(_model_with_layers(2), 2)
        scorer.install()
        scorer.arm(["r1"])
        x = torch.randn(8, 4)
        for layer in scorer.model.layers:
            layer.self_attn(x)
        scorer.disarm()
        assert scorer.slice_into(type("S", (), {"get": lambda self, k: None})(), type("B", (), {"query_start_loc": None})()) is False
        scorer.uninstall()

    def test_slice_unknown_request(self):
        scorer = HiddenSimilarityScorer(_model_with_layers(2), 2)
        scorer.install()
        scorer.arm(["ghost"])
        x = torch.randn(4, 4)
        for layer in scorer.model.layers:
            layer.self_attn(x)
        scorer.disarm()

        class Batch:
            query_start_loc = [0, 4]
            req_id_to_index = {"ghost": 0}

        class Store:
            def __init__(self):
                self.states = {}

            def get(self, req_id):
                return self.states.get(req_id)

        assert scorer.slice_into(Store(), Batch()) is False
        scorer.uninstall()

    def test_hook_ignored_when_disarmed(self):
        scorer = HiddenSimilarityScorer(_model_with_layers(1), 1)
        scorer.install()
        # Not armed: forward must not populate buffers.
        x = torch.randn(4, 4)
        scorer.model.layers[0].self_attn(x)
        assert scorer.buffers == {}
        scorer.uninstall()

    def test_arm_clears_previous_buffers(self):
        scorer = HiddenSimilarityScorer(_model_with_layers(1), 1)
        scorer.install()
        scorer.arm(["r1"])
        scorer.model.layers[0].self_attn(torch.randn(4, 4))
        scorer.disarm()
        assert len(scorer.buffers) == 1
        scorer.arm(["r2"])  # re-arm resets
        assert scorer.buffers == {}
        scorer.uninstall()
