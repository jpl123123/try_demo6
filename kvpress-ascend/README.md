# kvpress-ascend

Monkeypatch adapter of [NVIDIA kvpress](https://github.com/NVIDIA/kvpress) KV-cache
compression **presses** to **vllm-ascend v0.23.0** (vLLM V1 paged block-table KV cache).

**Zero modification of vllm-ascend source.** The package registers itself as a vLLM
general plugin (`vllm.general_plugins`), patches the V1 `Scheduler` (engine-core
process) and the `NPUWorker`/`NPUModelRunner` (worker process) at runtime, and keeps
the originals for clean uninstall.

## How the kvpress mechanism is translated

| kvpress (transformers) | kvpress-ascend (vllm V1) |
|---|---|
| forward hook on `layer.self_attn` after each attention | worker-side hook in `execute_model` at the prefill boundary (and periodically during decode for `DecodingPress`) |
| dense `cache.layers[l].keys/values` tensor, truncated after scoring | paged KV cache: score tokens, **select physical blocks**, rewrite `input_batch.block_table` rows, `commit_block_table` |
| cache write-back is local to the model process | removed blocks must be freed in the engine-core: picklable compression events travel back via `model_runner_output` and `update_from_output` frees them per KV group (`req_to_blocks`, `block_pool.free_blocks`) |
| `ScorerPress.score(...) -> (bsz, kv_heads, seq_len)` top-k gather | `ScorerPress.score(PressInput) -> per-token scores`; per-block aggregation (`max`/`mean`) + block top-k with protected sink prefix |

### Presses ported (block-space)

- **StreamingLLM** — sink blocks + recent blocks (no scores needed)
- **SnapKV** — observation window protected + top-scored blocks
- **H2O** — heavy hitters + protected recent tail
- **PyramidKV** — original per-layer pyramid budgets, conserved total budget
  via the mean of per-layer budgets; budget-weighted block ranking when scores exist
- **Knorm** — key norms read directly from the paged KV-cache tensor
- **TOVA** — last block always protected
- **DecodingKnorm** — decode-stage compression every `KVPRESS_ASCEND_INTERVAL` steps
  down to `KVPRESS_ASCEND_TARGET_SIZE` tokens

Score sources on Ascend: key norms (from the KV-cache tensors) and hidden-state
cosine-similarity buffers collected during eager prefill; fused attention kernels
do not expose attention weights, which is documented in each press docstring.

## Installation & usage (on the NPU machine)

```bash
pip install ./kvpress-ascend

# enable kvpress-ascend when launching vllm serve
export kvpress=1
export KVPRESS_ASCEND_PRESS=SnapKV        # SnapKV|StreamingLLM|H2O|PyramidKV|Knorm|TOVA|DecodingKnorm
export KVPRESS_ASCEND_RATIO=0.5
export KVPRESS_ASCEND_START_SIZE=32       # sink tokens (StreamingLLM)
export KVPRESS_ASCEND_WINDOW=32           # observation window (SnapKV/PyramidKV)
export KVPRESS_ASCEND_INTERVAL=128        # DecodingPress interval
export KVPRESS_ASCEND_TARGET_SIZE=2048    # DecodingPress target size
export KVPRESS_ASCEND_MIN_TOKENS=1024     # skip requests shorter than this
export KVPRESS_ASCEND_LOG=1               # logging switch (below)

vllm serve /softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp ... (unchanged)
```

The plugin loads automatically through vLLM's `vllm.general_plugins` entry point;
nothing else needs to change.

## Logging switch (per-inference verification)

`KVPRESS_ASCEND_LOG=1` (or `KVPRESS_ASCEND_LOG_CORE=1`) prints, at every inference
that enters the press core, the core-entry line with the core parameters:

```
[kvpress-ascend][CORE] press=SnapKV entered compress() req=req-A layer=all total_tokens=2048 blocks=128 block_size=16 prefill_len=2048 | ratio=0.500 window=32 kernel=5
[kvpress-ascend][HOOK] worker compressed req=req-A press=SnapKV gid=0 blocks=128->64 tokens=2048->1024 | ratio=0.500 window=32 kernel=5
[kvpress-ascend][HOOK] Scheduler.update_from_output entered (patched) step=5 events=2 applied=2
[kvpress-ascend][HOOK] Scheduler freed blocks step=5 freed=193
```

Grep `[kvpress-ascend][CORE]` to verify the patches entered the press core with the
expected parameters on every compressed request.

## Simulated debug (no NPU needed)

The CPU-side simulation runs the **real** press cores, worker proxy (block-table
rewrites, events) and scheduler-side block freeing against fake vLLM objects:

```bash
KVPRESS_ASCEND_LOG=1 KVPRESS_ASCEND_LOG_CORE=1 \
KVPRESS_ASCEND_PRESS=SnapKV KVPRESS_ASCEND_RATIO=0.5 \
python -m kvpress_ascend.simulate
```

Tests (no vllm needed):

```bash
python tests/test_kvpress_ascend.py
```

## Environment variables

| Variable | Default | Meaning |
|---|---|---|
| `kvpress` / `KVPRESS_ASCEND_ENABLE` | off | master switch |
| `KVPRESS_ASCEND_PRESS` | `SnapKV` | press family |
| `KVPRESS_ASCEND_RATIO` | `0.5` | compression ratio |
| `KVPRESS_ASCEND_START_SIZE` | `32` | sink tokens |
| `KVPRESS_ASCEND_WINDOW` | `32` | SnapKV/PyramidKV window |
| `KVPRESS_ASCEND_INTERVAL` | `128` | decode compression interval |
| `KVPRESS_ASCEND_TARGET_SIZE` | `0` | decode target size (DecodingPress) |
| `KVPRESS_ASCEND_MIN_TOKENS` | `1024` | skip short prompts |
| `KVPRESS_ASCEND_ALLOW_SPEC` | off | **allow compression under MTP/EAGLE spec decode (see below)** |
| `KVPRESS_ASCEND_LOG` / `KVPRESS_ASCEND_LOG_CORE` | off | per-inference core logs |
| `KVPRESS_ASCEND_SIMULATE` | off | run the CPU simulation |

## Speculative decoding (MTP/EAGLE) safety gate

**Default: compression is disabled when speculative decoding is active.**
The drafter cross-attends over the main KV cache and reads the draft-group
block tables; rewriting/freeing blocks at the prefill boundary has been
observed to produce 0% draft acceptance followed by an HCCL watchdog failure
(ERR02005) on vllm-ascend v0.23.0 (see `CRASH_ANALYSIS_20260821.md`). The
worker logs one warning when the gate trips:

```
[kvpress-ascend][WARN] speculative decoding detected (MTP/EAGLE): compression
DISABLED for safety ... Set KVPRESS_ASCEND_ALLOW_SPEC=1 to force-enable ...
```

To force-enable after an A/B run (see the crash-analysis doc for the exact
procedure): `export KVPRESS_ASCEND_ALLOW_SPEC=1`, prefer a small ratio with
`StreamingLLM`, and watch `Mean acceptance length` / `Per-position
acceptance rate` in the SpecDecoding metrics.

## Layout

```
kvpress_ascend/
├── plugin.py                 # vllm.general_plugins entry point
├── envs.py                   # configuration
├── logging_control.py        # [kvpress-ascend] log plumbing
├── core/                     # state, events, block selection, kv readers
├── presses/                  # BasePress / ScorerPress + 7 ports
├── integration/              # scheduler patch, worker patch, installer
└── simulate/                 # fake vLLM objects + debug runner
```
