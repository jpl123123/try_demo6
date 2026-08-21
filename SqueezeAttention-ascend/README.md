# SqueezeAttention-ascend

Monkeypatch adapter of [SqueezeAttention](https://github.com/microsoft/SqueezeAttention)
(2D KV-cache management: layer-wise optimal budget + StreamingLLM-style drop) to
**vllm-ascend v0.23.0** (vLLM V1 paged block-table KV cache).

**Zero modification of vllm-ascend source.** Registers as a vLLM general plugin
(`vllm.general_plugins`), patches the V1 `Scheduler` and the `NPUWorker` /
`NPUModelRunner` at runtime.

## How the SqueezeAttention mechanism is translated

| SqueezeAttention (transformers) | SqueezeAttention-ascend (vllm V1) |
|---|---|
| **Calibration (prefill):** per-layer per-token `cosine_similarity(hidden_in, hidden_out)` collected in `hidd_data`, then `KMeans(3)` on per-layer means → 3 classes; class-3 (highest similarity) gets `percent * prompt_len`, others get `a * prompt_len` with `a = (L*ini_size - |C3|*percent)/|C1∪C2|` (total budget conserved) | same math in `core/calibration.py`; the hidden-similarity signal is collected by forward hooks on the model's attention layers (`integration/layer_hooks.py`), armed only during eager prefill, sliced per request with `query_start_loc` (accumulated across chunked-prefill chunks) |
| **Decode "real drop":** per layer keep `[0:start_size] + [-recent:]` | block-table drop: keep sink blocks + recent blocks; per-layer windows cannot be expressed in vLLM's shared block table, so the **effective global window = mean of the per-layer windows** (total budget invariant preserved); the per-layer windows and labels are logged at every calibration |
| `--ini_size`, `--KV_class3`, `--start_token` | `SQZ_ASCEND_INI_SIZE`, `SQZ_ASCEND_KV_CLASS3`, `SQZ_ASCEND_START_SIZE` |

Dropped blocks are freed in the engine-core exactly like kvpress-ascend: picklable
drop events ride the model-runner output back to `update_from_output`.

## Installation & usage (on the NPU machine)

```bash
pip install ./SqueezeAttention-ascend

# enable SqueezeAttention-ascend when launching vllm serve
export squeeze=1
export SQZ_ASCEND_INI_SIZE=0.21           # initial per-layer KV budget ratio
export SQZ_ASCEND_KV_CLASS3=0.08          # class-3 budget ratio (--KV_class3)
export SQZ_ASCEND_START_SIZE=4            # sink tokens (--start_token)
export SQZ_ASCEND_DECODE_DROP_INTERVAL=1  # decode steps between real drops
export SQZ_ASCEND_LOG=1                   # logging switch (below)

vllm serve /softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp ... (unchanged)
```

Notes for graph mode: the calibration hooks only run in eager prefill (the
launch command above uses `enforce_eager: true` for speculative decoding, so
prefill is eager). If no hook signal is available, calibration falls back to
uniform windows (`ini_size` per layer) and still performs the decode drops
(`SQZ_ASCEND_DROP_IN_GRAPH_MODE=1`).

## Logging switch (per-inference verification)

`SQZ_ASCEND_LOG=1` (or `SQZ_ASCEND_LOG_CORE=1`) prints core-entry lines with the
core parameters at every calibration and drop:

```
[squeeze-ascend][CORE] entered calibration req=req-A prefill_len=2048 | ini_size=0.210 kv_class3=0.080 start_size=4 global_window=430 windows_head=[164, 164, 164, 164, 164, 164] labels_head=[1, 1, 1, 1, 1, 1] scored_layers=24
[squeeze-ascend][CORE] entered drop_block_ids req=req-A stage=prefill gid=0 blocks=129->28 window=430 start_size=4 | ini_size=0.210 kv_class3=0.080 ...
[squeeze-ascend][CORE] entered drop_block_ids req=req-A stage=decode gid=0 blocks=29->28 window=430 start_size=4 | ...
```

Grep `[squeeze-ascend][CORE]` to verify the patch entered the calibration and
drop cores with the expected parameters on every request.

## Simulated debug (no NPU needed)

```bash
SQZ_ASCEND_LOG=1 SQZ_ASCEND_LOG_CORE=1 \
SQZ_ASCEND_INI_SIZE=0.21 SQZ_ASCEND_KV_CLASS3=0.08 \
python -m squeezeattention_ascend.simulate
```

The simulation runs the real hidden-similarity hooks on fake model layers, the
real KMeans calibration, the real block-table drops and the scheduler-side block
freeing. Tests (no vllm needed):

```bash
python tests/test_squeezeattention_ascend.py
```

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `squeeze` / `SQZ_ASCEND_ENABLE` | off | master switch |
| `SQZ_ASCEND_INI_SIZE` | `0.21` | initial per-layer budget ratio |
| `SQZ_ASCEND_KV_CLASS3` | `0.08` | class-3 budget ratio (alias `SQZ_ASCEND_PERCENT`) |
| `SQZ_ASCEND_START_SIZE` | `4` | sink tokens |
| `SQZ_ASCEND_DECODE_DROP_INTERVAL` | `1` | decode steps between drops |
| `SQZ_ASCEND_MIN_PROMPT_TOKENS` | `256` | skip short prompts |
| `SQZ_ASCEND_KMEANS_CLUSTERS` | `3` | KMeans cluster count |
| `SQZ_ASCEND_DROP_IN_GRAPH_MODE` | `1` | keep dropping when hooks unavailable |
| `SQZ_ASCEND_ALLOW_SPEC` | off | **allow drops under MTP/EAGLE spec decode (see below)** |
| `SQZ_ASCEND_LOG` / `SQZ_ASCEND_LOG_CORE` | off | per-inference core logs |

## Speculative decoding (MTP/EAGLE) safety gate

**Default: KV drops are disabled when speculative decoding is active.**
The drafter cross-attends over the main KV cache and reads the draft-group
block tables; rewriting/freeing blocks at the prefill boundary has been
observed to produce 0% draft acceptance followed by an HCCL watchdog failure
(ERR02005) on vllm-ascend v0.23.0 (see `CRASH_ANALYSIS_20260821.md`). The
worker logs one warning when the gate trips:

```
[squeeze-ascend][WARN] speculative decoding detected (MTP/EAGLE): KV drops
DISABLED for safety ... Set SQZ_ASCEND_ALLOW_SPEC=1 to force-enable ...
```

To force-enable after an A/B run (see the crash-analysis doc for the exact
procedure): `export SQZ_ASCEND_ALLOW_SPEC=1`, prefer a conservative
`SQZ_ASCEND_INI_SIZE`, and watch `Mean acceptance length` / `Per-position
acceptance rate` in the SpecDecoding metrics.

## Layout

```
squeezeattention_ascend/
├── plugin.py                 # vllm.general_plugins entry point
├── envs.py                   # configuration
├── logging_control.py        # [squeeze-ascend] log plumbing
├── core/                     # calibration (KMeans), drop, state, events, blocks
├── integration/              # layer hooks, scheduler patch, worker patch, installer
└── simulate/                 # fake vLLM objects + debug runner
```
