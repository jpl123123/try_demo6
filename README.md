# try_demo6 — kvpress-ascend & SqueezeAttention-ascend demo workspace

Monkeypatch adapters that bring two KV-cache compression tools to
**vllm-ascend v0.23.0** without modifying any vllm-ascend source.

## What is in this workspace

| Directory | Role |
|---|---|
| `kvpress-ascend/` | **New package**: NVIDIA kvpress presses (SnapKV, StreamingLLM, H2O, PyramidKV, Knorm, TOVA, DecodingKnorm) adapted to vLLM V1 block-table KV cache. vllm general plugin, `export kvpress=1` to enable. |
| `SqueezeAttention-ascend/` | **New package**: SqueezeAttention (KMeans layer-wise KV budget calibration + StreamingLLM-style drop) adapted to vLLM V1. vllm general plugin, `export squeeze=1` to enable. |
| `PLAN_AND_TODO.md` | Mechanism analysis + build plan + completion status. |
| `kvpress-main/` | Upstream kvpress source (reference, unmodified). |
| `SqueezeAttention-main/` | Upstream SqueezeAttention source (reference, unmodified). |
| `tri_3_5-fix-partial-rope-qwen35-v0.23.0/` | Reference project: triattention successfully integrated into vllm-ascend v0.23.0 (patterns reused). |
| `vllm-ascend-releases-v0.23.0/` | vllm-ascend v0.23.0 source (target runtime, unmodified). |

## Quick start

```bash
pip install ./kvpress-ascend
pip install ./SqueezeAttention-ascend

export kvpress=1 KVPRESS_ASCEND_PRESS=SnapKV KVPRESS_ASCEND_RATIO=0.5 KVPRESS_ASCEND_LOG=1
export squeeze=1 SQZ_ASCEND_INI_SIZE=0.21 SQZ_ASCEND_KV_CLASS3=0.08 SQZ_ASCEND_LOG=1

vllm serve <model> ...   # unchanged launch command
```

## Simulated debug (no NPU needed)

```bash
python -m kvpress_ascend.simulate            # CPU-side, real press cores
python -m squeezeattention_ascend.simulate   # CPU-side, real calibration + drop
python kvpress-ascend/tests/test_kvpress_ascend.py            # 21 checks
python SqueezeAttention-ascend/tests/test_squeezeattention_ascend.py  # 21 checks
```

See `kvpress-ascend/README.md` and `SqueezeAttention-ascend/README.md` for details.
