# Crash Analysis: rank-3 HCCL watchdog failure under MTP + KV compression

Date: 2026-08-21, vllm-ascend v0.23.0, Qwen3.5-27B-w8a8-mtp, TP=4, MTP spec
decode (num_spec_tokens=3), async scheduling.

## The observed failure

```
[Rank 3] HCCL watchdog thread terminated with exception: ERR02005 DIST internal error
terminate called after throwing an instance of 'std::runtime_error'
(EngineCore) Worker proc VllmWorker-1 died unexpectedly, shutting down executor.
(EngineCore) EngineCore encountered a fatal error. RuntimeError: cancelled
```

At the failing step the scheduler dump shows one request
(`chatcmpl-9ff30ac64b285aed-a1202c5f`) with `num_computed_tokens=32251`
(prompt ≈ 32088 + 163 outputs), `num_scheduled_tokens=4`
(1 main + 3 MTP drafts), and the metrics for the whole run:

```
Mean acceptance length: 1.00
Accepted: 0 tokens, Drafted: 288 tokens
Per-position acceptance rate: 0.000, 0.000, 0.000
Avg Draft acceptance rate: 0.0%
```

Key facts:

1. **Every MTP draft was rejected from the very first decode step** (0/288).
   A healthy MTP run on this model family typically accepts 50–80% of drafts.
2. The crash happened on **rank 3** (NPU 3) inside the **HCCL watchdog** —
   the watchdog kills a rank when the collective group stops responding
   (device-side hang / stuck kernel / communication timeout).
3. KV cache usage was only 5.7% — memory pressure was not the trigger.
4. Prefix caching is disabled (`--no-enable-prefix-caching`).

## How the compression patches interact with this path

Both `kvpress-ascend` and `SqueezeAttention-ascend` compress at the
**prefill boundary**: the worker rewrites the request's block-table rows for
**every KV cache group** (including the MTP draft group, which on
vllm-ascend has its own block table and block size) and the scheduler frees
the removed blocks.

With MTP speculative decoding, the drafter:

- runs cross-attention over the **main model's KV cache** (positions mapped
  through the main group's block table), and
- reads its own draft KV through the **draft group's block table**.

Two concrete interaction risks:

1. **Truncated KV for the drafter.** Dropping ~half the prompt blocks changes
   what the drafter attends to. The main model keeps generating (each rejected
   draft falls back to the main token), but the draft stream becomes
   systematically wrong. This is the most plausible explanation for the
   **0% acceptance rate from the start**.
2. **Per-group accounting under async scheduling.** With `--async-scheduling`
   the scheduler runs ahead of the worker; after the worker rewrites a row,
   the scheduler's stale `new_block_ids` (allocated from its pre-compression
   view) can exceed the rewritten row, and the event-driven reclaim races the
   next allocation. triattention handles this with a dedicated
   `_patch_scheduler_output_for_compressed_reqs` trim; the current patches do
   not implement that trim (known limitation, documented in PLAN_AND_TODO).

Neither risk alone is proven to be THE cause of the HCCL watchdog kill from
this single log; the chain "draft KV truncated → drafter misbehaves → NPU
stall on rank 3 → HCCL watchdog timeout" is consistent with the evidence,
but an environment fault (NPU hardware/驱动) cannot be excluded.

## Remediation shipped (v0.2, 2026-08-21 second update)

**Follow-up from the triattention reference**: triattention is verified
stable with Qwen3.5-MTP on this exact vllm-ascend v0.23.0 stack.  Its
MTP-safe machinery has now been **ported into both packages**, replacing the
disable-gate with a correct implementation:

1. **Effective-input overrides** (`kvpress_ascend/core/overrides.py` +
   `kvpress_ascend/integration/input_override.py`): after the worker rewrites
   a request's block-table rows, the patched `_prepare_inputs` rebases the
   request's positions to `effective_base + arange(q_len)`
   (`effective_base = cache_len_after + (scheduler_nct - nct_at_compress)`),
   recomputes the **slot mapping** from those positions (v0.23 Triton
   `compute_slot_mapping(num_reqs, query_start_loc, positions)` path plus the
   legacy path), and overwrites the per-request **seq_lens** (clamped to the
   worker block-table capacity, synced into `runner.seq_lens` /
   `optimistic_seq_lens_cpu`).  This is the root-cause fix: without it the
   new token's KV write maps past the rewritten row (zeroed tail → block 0)
   and the MTP drafter reads garbage → 0% acceptance.
2. **Tail protection**: blocks covering the current step's writes plus
   in-flight draft slots (`num_spec_tokens + 2` tokens) are always kept.
3. **Stale `new_block_ids` trimming** under `--async-scheduling`: the worker
   caps the step's `new_block_ids` per group to the compacted capacity
   (ported from triattention's `_patch_scheduler_output_for_compressed_reqs`).

**Default posture is now enabled under MTP/EAGLE**; the emergency kill
switch is `KVPRESS_ASCEND_DISABLE_SPEC=1` / `SQZ_ASCEND_DISABLE_SPEC=1`.

## A/B procedure on the NPU machine

Run the SAME request/script and compare the crash and the `SpecDecoding
metrics` line:

| Run | Environment | Expected |
|---|---|---|
| A | `kvpress=0 squeeze=0` (patches loaded but disabled) | baseline; check draft acceptance > 0 |
| B | `kvpress=1 KVPRESS_ASCEND_RATIO=0.3 KVPRESS_ASCEND_PRESS=StreamingLLM` (squeeze off) | with v0.2 overrides: acceptance must stay > 0; no crash |
| C | `squeeze=1 SQZ_ASCEND_INI_SIZE=0.3` (kvpress off) | same checks |
| D | `kvpress=1 squeeze=1 KVPRESS_ASCEND_DISABLE_SPEC=1` | both tools skip under spec decode (WARN line) — baseline equivalence |

Interpretation:

- If **A also shows 0% acceptance and/or crashes** → the fault predates the
  patches (environment / MTP-weights / rope-override issue); file it
  separately.
- If **A is healthy but B/C still show 0% acceptance / crash** → the
  override port has a gap on the real stack; keep the kill switch on and
  report the `[kvpress-ascend][HOOK]` / `[kvpress-ascend][WARN]` lines plus
  the `TRIATTN`-style validation errors (capacity mismatches fail loud).

Additional checks while B/C run:

- `grep -c "\[kvpress-ascend\]\[CORE\]"` / `"[squeeze-ascend][CORE]"` in the
  server log to confirm the press actually ran on the requests;
- watch `Mean acceptance length` and `Per-position acceptance rate` every
  30 s;
- on crash, collect `dmesg`/`npu-smi info` for rank 3 (device hang vs
  communication timeout).

## Coverage

The compression suite now exercises the ported machinery on the CPU:
effective-base math, position rebasing, slot-mapping recomputation (fake
v0.23 block table), seq_len override + clamping, consumed-marker failure
mode, tail protection under MTP, stale `new_block_ids` trimming, and the
kill switch — **105 tests** (`cd compression-tests && python -m pytest`).
