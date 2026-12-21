# ENGINE-LONGCTX-SWIGLU — attention_all long-context fix + swiglu/quant fusion test [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-LONGATTN` on `17dd6e0`.
Files kept: `engine/kernels/attention.metal` + `engine/Engine.swift` (device score buffer).
Swiglu fusion was tested, found slower, and reverted (no moe.metal change in this commit).

## 1. attention_all global-context bug (>1023 tokens) [M]
- Reported by ix-astra (#127): `attention_all` stored scores in threadgroup `scores[1024]`, but
  global visits use `first = 0` and iterate `j <= pos`; at `pos >= 1024`, `scores[j - first]`
  overflowed shared memory (critical correctness bug for long contexts).
- Fix: write/read scores through the existing arena device `score` buffer
  (`24 * cap` floats, same indexing as the original `attention` kernel) with a
  `mem_threadgroup | mem_device` barrier between passes; `Engine.swift` binds `at("score")` as
  extra buffer. Shared `scores[1024]` removed (4 KiB less shared memory). Bias shared table
  already only fills/uses `dist <= min(pos,1023)` and skips bias at `dist >= 1024` like the
  original query/attention split.
- Validation:
  - Short context: full 26-token trace is **byte-identical** to old base `6502d1f`
    (`SHORT_TRACE_IDENTICAL=0`, clean run `METAL-perf2-engine-longfix-trace`); 128/128 IDs match.
  - Long context prompt **1028 tokens** (`t1.ids` repeated): fixed engine output matches old
    `6502d1f` kernel path (`long_fixed.out == long_base.out`, `LONG_IDS_MATCH`), clean runs
    `METAL-perf2-engine-longctx-fixed` (1028 prompt tokens in 21.64 s, 44.9 tok/s decode step) and
    `-longctx-base` (22.81 s, 38.0 tok/s).
  - Short-context A/B (`METAL-perf2-engine-longfix-ab`, clean=1): base 63.2/63.1 tok/s
    (15.81/15.83 ms GPU) vs fixed 63.5/63.2 tok/s (15.73/15.81 ms GPU) — no regression.

## 2. swiglu + quant_nvfp4 fusion (tested, rejected) [M]
- Implemented `swiglu_quant_nvfp4` in `moe.metal` (fused bf16 swiglu + exact NVFP4 block quant,
  writes `actq` directly; removes swiglu launch + barrier + act traffic) and launched 8 groups x
  72 threads (same as `quant_nvfp4`, 576 threads total).
- Output bits matched base 128/128 IDs, but decode was **slower**:
  - baseline (without fused swiglu): 63.4 tok/s, 15.77 ms GPU/token (`longfix-base`)
  - fused `swiglu_quant_nvfp4`: **59.7 tok/s, 16.73 ms GPU/token** (−~1 ms; clean run
    `METAL-perf2-engine-swiglu-nv`).
- Cause: original swiglu runs 9216 threads (36 threadgroups) and is latency/throughput heavy
  (tanh/sigmoid); folding it into the 8x72-thread quant launch (8 threadgroups) starves the GPU
  of parallelism. Reverted; do not retry without a multi-threadgroup swiglu design or keeping
  swiglu separate (e.g. fuse into expert output instead).
- Remaining documented candidate: `controller_up+norm` (expected same under-parallelization risk
  if folded into one threadgroup per stream; would need multi-threadgroup design or only fuse
  small kernels).
