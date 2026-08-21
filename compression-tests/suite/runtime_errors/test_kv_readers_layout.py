"""Runtime-error coverage: KV-layout inference for dense key readers.

The reader must normalize every plausible physical layout, return ``None``
(never crash) for unreadable ones, and reject out-of-range block ids so a
scoring press degrades to its unscored fallback.

Fidelity: L0 (skill §4.2).
"""

from __future__ import annotations

import pytest

from kvpress_ascend.core.kv_readers import gather_dense_keys, key_norm_scores


@pytest.mark.runtime_errors
class TestKvReadersLayout:
    def test_4d_layout(self, faulty_kv_cache):
        cache = faulty_kv_cache("4d")
        dense = gather_dense_keys(cache, [0, 1, 2], 16, device="cpu")
        assert dense is not None and dense.shape == (48, 8, 32)
        scores = key_norm_scores(dense)
        assert len(scores) == 48

    def test_5d_nz_layout(self, faulty_kv_cache):
        cache = faulty_kv_cache("5d_nz")
        dense = gather_dense_keys(cache, [0, 1], 16, device="cpu")
        # NZ 5d flattens to [tokens, heads, dim_o * dim_i]
        assert dense is not None and dense.shape == (32, 8, 32)
        assert len(key_norm_scores(dense)) == 32

    def test_3d_flat_layout(self, faulty_kv_cache):
        cache = faulty_kv_cache("3d_flat")
        dense = gather_dense_keys(cache, [0], 16, device="cpu")
        assert dense is not None and dense.shape == (16, 1, 256)

    def test_unknown_2d_layout_returns_none(self, faulty_kv_cache):
        assert gather_dense_keys(faulty_kv_cache("2d"), [0], 16) is None

    def test_empty_cache_returns_none(self, faulty_kv_cache):
        assert gather_dense_keys(faulty_kv_cache("empty"), [0], 16) is None

    def test_non_tensor_returns_none(self, faulty_kv_cache):
        assert gather_dense_keys(faulty_kv_cache("non_tensor"), [0], 16) is None

    def test_out_of_range_block_ids_returns_none(self, faulty_kv_cache):
        cache = faulty_kv_cache("4d")
        assert gather_dense_keys(cache, [999], 16) is None

    def test_negative_block_ids_returns_none(self, faulty_kv_cache):
        cache = faulty_kv_cache("4d")
        assert gather_dense_keys(cache, [-1], 16) is None

    def test_none_cache_returns_none(self):
        assert gather_dense_keys(None, [0], 16) is None

    def test_knorm_press_degrades_without_keys(self, press_factory):
        """Knorm without dense keys falls back to an unscored selection."""
        from kvpress_ascend.presses.base_press import PressInput

        p = PressInput(req_id="r", block_ids=list(range(8)), block_size=16, total_tokens=128, prefill_len=128)
        result = press_factory("Knorm").compress(p)
        assert 0 < len(result.kept_block_ids) <= 8
