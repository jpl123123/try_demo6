# compression-ascend-tests

Systematic **pytest plugin + suite** for the two vllm-ascend v0.23.0
compression adapters (`kvpress-ascend`, `SqueezeAttention-ascend`),
targeting exactly the two axes the tools can break on:

1. **runtime errors** — every core failure mode must degrade gracefully
   (fallback + warning log) or raise the documented error, never crash the
   host loop;
2. **scheduling** — prefill-boundary triggers (incl. chunked prefill), decode
   interval drops, multi-request batches, multi-group (MTP) block sizes,
   scheduler-side block freeing, prefix-cache eviction, and the
   "new blocks appended after the hook" race.

The tests import the **real** cores from both packages and drive them over
fake vLLM objects, so the whole suite runs on any CPU machine — no vllm
package, no NPU, no sandbox hardware.

## Layout

```
compression-tests/
├── plugin.py          # the pytest plugin: markers, fixtures, fault injection
├── conftest.py        # path setup + plugin registration (pytest_plugins)
├── suite/
│   ├── runtime_errors/
│   │   ├── test_press_validation.py      # bad params, ratio bounds, empty inputs
│   │   ├── test_block_table_errors.py    # rewrite failures, invalid kept sets
│   │   ├── test_event_transport.py       # pickle, attach/read, lost frames
│   │   ├── test_kv_readers_layout.py     # 4D/5D-NZ/3D layouts, garbage, OOB ids
│   │   ├── test_calibration_errors.py    # KMeans degeneracy, NaN, budget invariant
│   │   └── test_hook_failures.py         # scorer install/arm/slice failures
│   └── scheduling/
│       ├── test_prefill_boundary.py      # prefill triggers, chunked prefill, gates
│       ├── test_decode_interval.py       # DecodingPress interval/target accounting
│       ├── test_multi_request.py         # per-request independence, lifecycle
│       ├── test_multi_group.py           # MTP multi-group block sizes, per-gid events
│       ├── test_scheduler_reclaim.py     # free accounting, races, prefix eviction
│       └── test_full_loop.py             # end-to-end loops + [CORE] log assertions
```

## Running

```bash
cd compression-tests
/opt/anaconda3/bin/python -m pytest -q                      # everything (79 tests)
/opt/anaconda3/bin/python -m pytest -m runtime_errors -q    # failure modes only
/opt/anaconda3/bin/python -m pytest -m scheduling -q        # scheduling only
```

Requires `numpy`, `torch` (CPU), `sklearn`, `pytest` — exactly what the
packages' own simulations need.

## Installing as a pytest plugin (optional)

```bash
pip install ./compression-tests
# then, from any directory with the two packages importable:
pytest -p compression_ascend --markers
```

## What the fault injection covers

| Fixture | Faults |
|---|---|
| `faulty_block_table` | missing numpy buffer, `add_row` raising, missing row counts, short buffer, pre-filled rows |
| `faulty_kv_cache` | canonical 4D, NZ 5D, flattened 3D, unknown 2D, empty, non-tensor, out-of-range/negative block ids |
| `event_bus` | pickle round trip, missing `kv_connector_output`, `None` output (async path), frozen output, garbage reads |
| presses | ratio out of range, unknown press names, `beta<1`, empty blocks, score-length mismatch, no-key fallback |
| calibration | empty layers, single-value clusters, NaN means, fewer layers than clusters, negative similarities, budget conservation |

## Guarantees checked by the scheduling suite

- compression fires exactly once after prefill completes, never mid-chunk;
- `DecodingPress` honors interval and target size, with effective-cache-length
  accounting after the first compression;
- per-request rows and events stay independent; finished requests are
  cleaned up;
- multi-group rewrites/frees use each group's own block size;
- removed blocks are freed exactly once, `num_cached_block` stays
  consistent, prefix-cache metadata is evicted before reuse, and blocks the
  worker appended after its hook ran are preserved;
- the full prefill→decode loops emit the per-inference
  `[kvpress-ascend][CORE]` / `[squeeze-ascend][CORE]` logs with core params.
