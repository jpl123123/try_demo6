# kvpress-ascend & SqueezeAttention-ascend — Plan & TODO

Target: adapt `kvpress-main` and `SqueezeAttention-main` to `vllm-ascend-releases-v0.23.0`
**purely via monkeypatch packages** (zero modification of vllm-ascend code), installable with
`pip install`, toggled by `export kvpress=1` / `export squeeze=1` when launching
`vllm serve` on Ascend.

---

## 1. Mechanism analysis (from reading the three repos)

### 1.1 kvpress-main (transformers-based KV cache compression)

| kvpress concept | File | How it works |
|---|---|---|
| `BasePress` | `kvpress/presses/base_press.py` | `@dataclass`; `compress(module, hidden_states, keys, values, attentions, kwargs) -> (keys, values)`. Context manager `press(model)` registers **forward hooks** on every `layer.self_attn` (`register_forward_hook(with_kwargs=True)`); hook runs only when `is_prefilling(cache_position, q_len)`; reads `cache.layers[layer_idx].keys/values` from transformers `DynamicCache`, compresses, writes truncated tensors back. |
| `ScorerPress` | `kvpress/presses/scorer_press.py` | `compression_ratio`; `score(...) -> (bsz, num_kv_heads, seq_len)`; keeps `topk(n_kept)` indices and gathers keys/values. |
| Attention patch | `kvpress/attention_patch.py` | Wraps `ALL_ATTENTION_FUNCTIONS` to support head-wise key masking (`masked_key_indices`) used by AdaKV-class presses. |
| ~50 presses | `kvpress/presses/*.py` | SnapKV, StreamingLLM, H2O, PyramidKV, Knorm, TOVA, AdaKV, ... |

**Key mechanism to translate:** “after attention of layer *l* during prefill, score the KV of that
layer and drop the lowest-score tokens, keeping the cache dense/truncated”.

### 1.2 SqueezeAttention-main (layer-wise KV budget + StreamingLLM-style drop)

| File | How it works |
|---|---|
| `utils_hh/modify_llama_drop.py` (`LlamaModel_squeeze`, `LlamaAttention_squeeze`, `convert_squeeze_llama`) | Phase 1 (**prefill calibration**): each layer computes per-token importance `hidd_data[idx] = cosine_similarity(hidden_in, hidden_out)` of the attention layer (per token), then **KMeans(3)** on per-token mean scores → 3 layer classes; per-layer KV budgets `sliding_windows[l]`: class-3 layers get `percent * prompt_len`, class-1/2 layers get `a * prompt_len` with `a = (L*ini_size - |C3|*percent)/|C1∪C2|` (conserves total budget = `ini_size * prompt_len`). |
| decode stage (“real drop”) | per layer: keep first `start_size` tokens (sink) + last `recent = window_l - start_size` tokens; i.e. StreamingLLM drop with layer-specific window. |
| `pred.py` | `--ini_size` (initial budget ratio), `--KV_class3` (class-3 budget ratio), `--start_token`, `--enable_squeeze`. |

**Key mechanism to translate:** two-stage: (1) prefill-time per-layer importance calibration via
hidden-state cosine similarity + KMeans to derive per-layer windows; (2) decode-time real KV drop
(sink + recent) using those windows.

### 1.3 vllm-ascend v0.23.0 (V1 engine) — target surfaces

| Surface | Location (read) | Notes |
|---|---|---|
| `NPUWorker` | `vllm_ascend/worker/worker.py` | `init_device`, `execute_model`; `model_runner` is `NPUModelRunner`. |
| `NPUModelRunner` | `vllm_ascend/worker/model_runner_v1.py` | `execute_model(scheduler_output)`, `_update_states`, `input_batch`, `requests`, `cache_config`, `kv_cache` (dict of per-layer NPU tensors), `model`. |
| `NPUInputBatch` | `vllm_ascend/worker/npu_input_batch.py` | `req_id_to_index`, `num_computed_tokens_cpu`, `num_prompt_tokens`, `block_table = MultiGroupBlockTable`. |
| `MultiGroupBlockTable` / `BlockTable` | `vllm_ascend/worker/block_table.py` | per-group `block_tables`; each `BlockTable.block_table.np` (CPU numpy rows) + `num_blocks_per_row` + `block_size` (logical) + `commit_block_table(num_reqs)`; `add_row(block_ids, row_idx)` resets a row; `clear_row`. Worker-side rows must be rewritten **before** `commit_block_table` so the NPU tensor follows. |
| Scheduler (engine-core process) | `vllm.v1.core.sched.scheduler.Scheduler` (upstream vllm, not vendored here) | `schedule() -> SchedulerOutput`, `update_from_output(scheduler_output, model_runner_output)`, `kv_cache_manager` (`vllm.v1.core.kv_cache_manager`), `requests`, `block_size`; on multi-group models `kv_cache_manager.coordinator.single_type_managers[gid]` with `req_to_blocks[req_id]` (list of `KVCacheBlock`), `block_pool.free_blocks(blocks)`, `num_cached_block`. |
| Cross-process events | `vllm.v1.outputs.ModelRunnerOutput` / `KVConnectorOutput` | triattention ships events via `kv_connector_output.kv_cache_events` (declared field) plus dynamic attributes on `model_runner_output`/`scheduler_output`; scheduler consumes in `update_from_output`. |

### 1.4 triattention reference (successful prior integration) — patterns to reuse

`tri_3_5-fix-partial-rope-qwen35-v0.23.0/triattention/`:

- **Plugin**: `setup.py` entry point `vllm.general_plugins: triattention = triattention.vllm.plugin:register_triattention_backend`. Plugin reads env, bridges legacy vars, installs patches.
- **Scheduler patch** (`integration_monkeypatch.py` + `scheduler.py`): wrap `Scheduler.__init__` (attach config), `schedule` (attach per-request signals to `SchedulerOutput`), `update_from_output` (consume worker events → `_apply_compression_events` → per-group `manager.req_to_blocks[req_id]` rewrite + `block_pool.free_blocks(reversed(removed))` + prefix-cache `_maybe_evict_cached_block`).
- **Worker patch** (`integration_monkeypatch.py` + `worker.py` + `runner.py`): wrap `NPUWorker.init_device` / `execute_model`; lazily install a **runner proxy** (`TriAttentionModelRunner`) whose `execute_model` intercepts `scheduler_output`, runs the compression hook per request, rewrites `input_batch.block_table` rows via `add_row`/`num_blocks_per_row`/`commit_block_table`, and attaches events.
- **Defensive style**: every upstream access goes through `getattr` with fallbacks; imports guarded; per-`class` original-method registry (`_ORIG_ASCEND_WORKER_METHODS[cls]`); `runtime_logging_enabled`; everything picklable.
- **Ascend multi-group**: `_resolve_group_block_sizes` reads `kv_cache_config.kv_cache_groups[gid].kv_cache_spec.block_size` (MTP/hybrid models); per-gid accounting in `_apply_compression_events`.

---

## 2. Design decisions (mechanism translation)

### 2.1 kvpress-ascend: press mechanism on vllm block cache

1. A press keeps the kvpress **API shape** (`BasePress`, `ScorerPress`, `compression_ratio`, `compress(...)`) but the inputs/outputs become **vllm block-space**:
   - input: `PressInput` = `{req_id, layer_idx(s), block_table_row, block_size, num_tokens, scores/hidden-states/keys as available, kwargs}`;
   - output: `PressResult` = `{kept_block_ids: list[int] (per kv group), kept_tokens: int, stats}`.
2. Compression runs **on the worker** at the end of a request's prefill (and optionally periodically during decode for `DecodingPress`-style presses), i.e. the vllm analogue of “after the prefill forward pass”.
3. The worker rewrites `input_batch.block_table` rows (kept physical block ids, `num_blocks_per_row`, `commit_block_table`) and emits a **compression event** (req_id, per-gid `block_ids_before`, `block_ids_after`, `retained_cache_len`, press name, core params, log payload) via `model_runner_output`.
4. The **scheduler** consumes events in `update_from_output`, frees removed blocks in `kv_cache_manager` (per-gid `req_to_blocks` shrink + `block_pool.free_blocks` + prefix-cache eviction), and keeps `num_computed_tokens` semantics consistent (best-effort, like triattention).
5. Score sources on NPU (no softmax scores available from fused kernels):
   - `Knorm`: key norm — dense keys gathered from `kv_cache[layer]` tensors with the block table (pure tensor ops, works in eager prefill);
   - `SnapKV`: first-window + top-scored blocks (score = hidden-state cosine similarity proxy per token, like `SimLayerKV`, collected from layer forward hooks during eager prefill);
   - `H2O`: top-scored by the same proxy / accumulated scores across layers;
   - `PyramidKV`: per-layer weights — token score = Σ_l weight_l · score_l, so layer-aware budgets survive the shared block table;
   - `StreamingLLM`: sink + recent blocks (no scores needed);
   - `TOVA`: values-norm proxy.
   - All presses work in **block granularity** (score of a block = max/mean of its token scores; round kept tokens up/down to block boundaries conservatively).
6. Logging switch (user requirement): every step where a press runs, log
   `[kvpress-ascend][CORE] press=<name> ratio=<r> entered compress() req=<id> layer=<l> num_blocks=<n> kept_blocks=<k> ...`
   plus hook-entry logs. Controlled by `KVPRESS_ASCEND_LOG` / `KVPRESS_ASCEND_LOG_CORE` / `kvpress` env.

### 2.2 SqueezeAttention-ascend: calibration + per-layer window on vllm block cache

1. **Prefill calibration (worker, eager prefill only)**: install forward hooks on `model.layers[l].self_attn` (vllm `Attention` layers) computing per-token cosine similarity of layer input vs output hidden states, exactly like `hidd_data` in the original; then KMeans(3) → 3 classes; per-layer windows `sliding_windows[l]` with budget conservation formula from the original (`a = (L*ini − |C3|*percent)/|C1∪C2|`). If graph-mode prefill prevents hooks, fall back to uniform windows (`ini_size`) with a warning log.
2. **Shared block table**: vllm uses one block table per KV group shared by all layers, so per-layer windows cannot be physically different. Translation: keep the total-budget invariant — global window = `round(Σ_l window_l / L)`; log the per-layer windows + the effective global window (this is the documented approximation).
3. **Decode-stage real drop**: on each decode step (or every `interval` steps), keep sink blocks (`start_size` tokens) + recent blocks (`window_global − start_size`) per request by rewriting the block table row and emitting events → scheduler frees blocks (identical plumbing as kvpress-ascend, shared helper module `squeezeattention_ascend` uses its own copy).
4. Logging switch: `[squeeze-ascend][CORE] entered calibration/drop ...` with core params (`ini_size`, `KV_class3`, `start_size`, per-layer windows, KMeans labels), gated by `SQZ_ASCEND_LOG` / `squeeze` env.

### 2.3 Shared plumbing (each package self-contained, no cross-dependency)

- `envs.py`: read env (`<PKG>_ENABLE`, `<PKG>_LOG`, `KVPRESS_ASCEND_*` / `SQZ_ASCEND_*`); also honor bare `kvpress` / `squeeze` env.
- `integration/monkeypatch.py`: idempotent install/uninstall; keeps originals; patches
  `vllm.v1.core.sched.scheduler.Scheduler` (init/schedule/update_from_output) and
  `vllm_ascend.worker.worker.NPUWorker` (init_device/execute_model) + `NPUModelRunner` if needed.
- `integration/events.py`: picklable event bag; attach via `kv_connector_output.kv_cache_events` + dynamic attrs; consume in `update_from_output`.
- `simulate/`: CPU-only fake scheduler/worker/block-table harness that runs the **real** press/core code with torch tensors and prints the same logs — this is the “simulated debug” (no NPU available on this machine).
- `tests/`: plain-python tests (runnable with `python tests/...`) covering core logic, event round-trip, block rewrite, and simulate runs.

---

## 3. Package layouts

```
try_6/
├── PLAN_AND_TODO.md
├── kvpress-ascend/
│   ├── pyproject.toml / setup.py        (entry point vllm.general_plugins)
│   ├── README.md
│   ├── kvpress_ascend/
│   │   ├── __init__.py
│   │   ├── plugin.py
│   │   ├── envs.py
│   │   ├── logging_control.py
│   │   ├── core/{__init__,state,events,block_selection,kv_readers}.py
│   │   ├── presses/{__init__,base_press,scorer_press,streaming_llm,snapkv,h2o,pyramidkv,knorm,tova,decoding_press}.py
│   │   ├── integration/{__init__,scheduler_patch,worker_patch,monkeypatch}.py
│   │   └── simulate/{__init__,fake_objects,debug_runner}.py
│   └── tests/...
└── SqueezeAttention-ascend/
    ├── pyproject.toml / setup.py        (entry point vllm.general_plugins)
    ├── README.md
    └── squeezeattention_ascend/
        ├── __init__.py
        ├── plugin.py
        ├── envs.py
        ├── logging_control.py
        ├── core/{__init__,calibration,windows,drop,events,state}.py
        ├── integration/{__init__,layer_hooks,scheduler_patch,worker_patch,monkeypatch}.py
        ├── simulate/{__init__,fake_objects,debug_runner}.py
        └── tests/...
```

---

## 4. TODO checklist (execution order)

- [x] T0. Read core logic: kvpress (base/scorer presses, pipeline), SqueezeAttention (modify_llama_drop, pred), triattention (plugin, scheduler/worker patches, events, reclaim sync), vllm-ascend (worker, model_runner_v1, npu_input_batch, block_table, kv cache managers).
- [x] T1. This plan document.
- [x] T2. kvpress-ascend scaffold (pyproject, plugin, envs, logging control).
- [x] T3. kvpress-ascend core: state, events, block selection, kv readers.
- [x] T4. kvpress-ascend presses: BasePress/ScorerPress + StreamingLLM/SnapKV/H2O/PyramidKV/Knorm/TOVA + DecodingPress wrapper.
- [x] T5. kvpress-ascend integration: scheduler patch, worker patch, monkeypatch installer.
- [x] T6. kvpress-ascend simulate + tests; run & fix (anaconda python 3.8 + torch CPU + numpy + sklearn). **21/21 checks pass.**
- [x] T7. SqueezeAttention-ascend scaffold.
- [x] T8. SqueezeAttention-ascend core: calibration (cosine sim + KMeans), windows, decode drop.
- [x] T9. SqueezeAttention-ascend integration: layer hooks, scheduler/worker patches, installer.
- [x] T10. SqueezeAttention-ascend simulate + tests; run & fix. **21/21 checks pass.**
- [x] T11. READMEs (usage: pip install, export kvpress=1 / export squeeze=1, log switch, simulate).
- [x] T12. Final cross-check: both packages pip-installed into a temp target, both `vllm.general_plugins` entry points resolve, both simulations print `[CORE]` entry logs with core parameters per inference, scheduler-side block freeing verified (193/313 blocks freed in sims), `compileall` clean.

## 6. Build notes & decisions

1. **Block granularity**: vLLM V1 KV cache is paged; presses select physical blocks (per-token scores aggregated per block, sink/recent protected). Token counts are rounded up to block boundaries (``KVPRESS_ASCEND_BLOCK_PAD``).
2. **Cross-process plumbing**: worker rewrites ``input_batch.block_table`` rows and ships picklable events via ``kv_connector_output.kv_cache_events`` + dynamic attrs; scheduler ``update_from_output`` frees removed blocks per KV group with prefix-cache eviction (triattention-proven pattern).
3. **Multi-group/MTP**: per-gid accounting via ``block_ids_before``/``block_ids_after``; new blocks appended by ``_update_states`` after the hook are preserved (``original_count`` logic).
4. **Score sources on Ascend**: fused kernels expose no attention weights → Knorm uses key norms from the KV tensors; SnapKV/H2O/PyramidKV/TOVA use hidden-state cosine-similarity buffers (eager prefill hooks, same signal as SimLayerKV/SqueezeAttention) with graceful fallback to protected-prefix selection.
5. **SqueezeAttention shared block table**: per-layer windows can't be physical → effective global window = mean of per-layer windows (total-budget invariant preserved); per-layer windows/labels are logged at each calibration.
6. **Logging switch**: ``KVPRESS_ASCEND_LOG``/``KVPRESS_ASCEND_LOG_CORE`` and ``SQZ_ASCEND_LOG``/``SQZ_ASCEND_LOG_CORE`` print ``[kvpress-ascend][CORE]`` / ``[squeeze-ascend][CORE]`` lines with core parameters at every inference entering the cores.
7. **Simulated debug**: ``python -m kvpress_ascend.simulate`` and ``python -m squeezeattention_ascend.simulate`` run the real cores against fake vLLM objects (no NPU, no vllm package needed).
8. **Packaging**: ``setup.py`` (full metadata) + minimal ``pyproject.toml`` so both modern and legacy pip/setuptools produce correct wheels with the ``vllm.general_plugins`` entry points.

---

## 5. Usage sketch (target machine)

```bash
pip install ./kvpress-ascend
pip install ./SqueezeAttention-ascend

# launch vllm-ascend with either/both tools
export kvpress=1            # enable kvpress-ascend
export KVPRESS_ASCEND_PRESS=SnapKV
export KVPRESS_ASCEND_RATIO=0.5
export KVPRESS_ASCEND_LOG=1 # per-inference core-entry + params logs

export squeeze=1            # enable SqueezeAttention-ascend
export SQZ_ASCEND_INI_SIZE=0.21
export SQZ_ASCEND_KV_CLASS3=0.08
export SQZ_ASCEND_LOG=1

vllm serve /softwarePlatform/c00879303/Qwen3.5-27B-w8a8-mtp ... (unchanged)
```

Local simulated debug (no NPU needed):

```bash
/opt/anaconda3/bin/python -m kvpress_ascend.simulate
/opt/anaconda3/bin/python -m squeezeattention_ascend.simulate
```
