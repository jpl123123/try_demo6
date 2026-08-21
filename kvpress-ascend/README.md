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
| `KVPRESS_ASCEND_DISABLE_SPEC` | off | **emergency kill switch: skip compression under MTP/EAGLE** |
| `KVPRESS_ASCEND_LOG` / `KVPRESS_ASCEND_LOG_CORE` | off | per-inference core logs |
| `KVPRESS_ASCEND_SIMULATE` | off | run the CPU simulation |

## Speculative decoding (MTP/EAGLE): enabled by default since v0.2

Compression under MTP/EAGLE is **enabled** because the package now ships the
mechanism that makes triattention MTP-safe on vllm-ascend v0.23.0 (ported
from `tri_3_5-fix-partial-rope-qwen35-v0.23.0`):

1. **Effective-input overrides** (`core/overrides.py` +
   `integration/input_override.py`): after the worker rewrites a request's
   block-table rows, the patched `_prepare_inputs` rebases the request's
   positions to `effective_base + arange(q_len)`, recomputes the **slot
   mapping** from those positions (both the v0.23 Triton path and the legacy
   path), and overwrites the per-request **seq_lens** (clamped to the worker
   block-table capacity, synced into `runner.seq_lens` /
   `optimistic_seq_lens_cpu`). Without this, the new token's KV write would
   land beyond the rewritten row (zeroed tail → block 0) and MTP drafts
   would read garbage — the failure signature observed in
   `CRASH_ANALYSIS_20260821.md`.
2. **Tail protection**: the blocks covering the current step's writes plus
   in-flight draft slots (`num_spec_tokens + 2` tokens) are always kept, so
   the rebased positions always map into a live block.
3. **Stale `new_block_ids` trimming**: under `--async-scheduling` the
   scheduler allocates from its pre-compression view; the worker caps the
   step's `new_block_ids` to the compacted capacity.

Emergency kill switch (still available): `export KVPRESS_ASCEND_DISABLE_SPEC=1`
skips all compression for speculative-decoding requests and logs one WARN.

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
