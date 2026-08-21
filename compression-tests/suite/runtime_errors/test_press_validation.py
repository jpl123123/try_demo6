"""Runtime-error coverage: press construction and input validation.

Every invalid input must either raise the documented error at construction/
call time or degrade to a safe no-op result — never corrupt the block table.

Fidelity: L0 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.presses.base_press import PressInput
from kvpress_ascend.presses.decoding_press import DecodingPress
from kvpress_ascend.presses.scorer_press import ScorerPress


@pytest.mark.runtime_errors
class TestPressValidation:
    def test_ratio_out_of_range_rejected(self, press_factory):
        for name in ("SnapKV", "StreamingLLM", "H2O", "PyramidKV", "Knorm", "TOVA"):
            with pytest.raises(AssertionError):
                press_factory(name, KVPRESS_ASCEND_RATIO=1.0)
            with pytest.raises(AssertionError):
                press_factory(name, KVPRESS_ASCEND_RATIO=-0.1)

    def test_unknown_press_name_rejected(self, press_factory):
        with pytest.raises(ValueError):
            press_factory("NoSuchPress")

    def test_beta_below_one_rejected(self):
        from kvpress_ascend.presses.pyramidkv import PyramidKVPress

        with pytest.raises(AssertionError):
            PyramidKVPress(compression_ratio=0.5, beta=0)

    def test_decoding_press_requires_scorer(self):
        from kvpress_ascend.presses.streaming_llm import StreamingLLMPress

        with pytest.raises(AssertionError):
            DecodingPress(base_press=StreamingLLMPress())  # not a ScorerPress

    def test_ratio_zero_is_noop(self):
        """ratio=0 must return the input blocks untouched (compressed=False)."""
        from kvpress_ascend.presses.snapkv import SnapKVPress

        p = PressInput(
            req_id="r", block_ids=[1, 2, 3], block_size=16, total_tokens=48,
            prefill_len=48, scores=[1.0, 2.0, 3.0],
        )
        result = SnapKVPress(compression_ratio=0.0).compress(p)
        assert result.kept_block_ids == [1, 2, 3]
        assert result.stats["compressed"] is False

    def test_empty_block_list_is_noop(self, press_factory):
        p = PressInput(req_id="r", block_ids=[], block_size=16, total_tokens=0, prefill_len=0)
        for name in ("SnapKV", "StreamingLLM", "H2O", "PyramidKV", "Knorm", "TOVA"):
            result = press_factory(name).compress(p)
            assert result.kept_block_ids == []

    def test_mismatched_scores_length_falls_back(self):
        """A score signal shorter than the cache must not crash (pads with 0)."""
        from kvpress_ascend.presses.h2o import H2OPress

        p = PressInput(
            req_id="r", block_ids=list(range(8)), block_size=16, total_tokens=128,
            prefill_len=128, scores=[1.0],  # far shorter than 128 tokens
        )
        result = H2OPress(compression_ratio=0.5).compress(p)
        assert len(result.kept_block_ids) <= 8
        assert result.kept_block_ids == sorted(result.kept_block_ids)

    def test_min_tokens_gate(self):
        """Requests below KVPRESS_ASCEND_MIN_TOKENS are skipped by the worker."""
        import os

        os.environ["KVPRESS_ASCEND_MIN_TOKENS"] = "1024"
        from kvpress_ascend.envs import KVPressAscendConfig

        cfg = KVPressAscendConfig.from_env()
        assert cfg.min_compress_tokens == 1024
        os.environ.pop("KVPRESS_ASCEND_MIN_TOKENS", None)
