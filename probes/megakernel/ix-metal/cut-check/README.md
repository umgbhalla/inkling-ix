# cut-check: variants for check steps on main engine/

Build against `engine/` (main) with:

    taskpolicy -b nice -n 19 bash probes/megakernel/ix-metal/cut-check/build.sh

The metallib includes stock main kernels plus:
- `lane_step_wo_conv`, `gemm_step_wo_conv`: `wo-conv-check` folds output projection,
  conv_static and save_history into one kernel for 2..8-token checks.
  Run: `cut MODEL IDS WIDTH pair 40 0 1 wo-conv-check`.
- `head_screen_matrix`: `head-matrix` and `head-matrix-all` run the matrix-form
  5-bit head screen for widths 4..8, followed by reduce, compact, gather+fallback
  and pick side by side with separate per-token buffers. `head-matrix` keeps
  HEAD_CAP=16384 and falls back on overflow; `head-matrix-all` sets candidate
  capacity to VOCAB (whole vocabulary), so every survivor goes through the exact
  BF16 gather and full fallback runs only for nonfinite values or bad norm (or an
  empty candidate list). Certificate unchanged. Pair run:
  `IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
   $PWD/probes/megakernel/ix-metal/cut-check/build/cut MODEL IDS 4 pair 40 0 1 head-matrix-all`
  and same with WIDTH=8. Pair mode prints one
  `HEADMATRIX width=... counts=... fallback=... step=... pos=... tokens=...`
  line for every candidate step (4 validation steps and every timed candidate step).
- Walk mode checks a whole whitespace-separated ids file in checks of WIDTH from
  positions 0, WIDTH, 2*WIDTH, ... (last chunk may be shorter):
  `IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
   $PWD/probes/megakernel/ix-metal/cut-check/build/cut MODEL IDS 4 walk head-matrix-all`
  The optional last arg picks `head-matrix-all` or `head-matrix` (default
  `head-matrix`). It prints `HEADMATRIX ...` for every chunk and ends with
  `HEADMATRIX_SUMMARY variant=... width=... steps=... tokens=... min=... median=... p90=... max=... fallbacks=... fallback_cost_ms=1.55`
  where counts are over every token, median is the usual midpoint median, p90 is
  nearest-rank (ceil(0.9*N)-th sorted value), and fallbacks is the number of
  tokens taking the full-head fallback.
- One fallback costs about 1.55 ms for that token [M]: clean engine-style receipt
  `probes/results/clean/METAL-perf2-headscreen-engine/run-1.out` is 1.170 ms/token
  normal vs 2.716 ms/token with forced fallback (471/471). The full-head read floor
  is 923 MB / ~510 GB/s = 1.81 ms [E]; budget 1.5 to 1.9 ms per fallback token.

Meanings: `PAIR ... AB_saved/BA_saved` are median full-step GPU savings in ms;
`same_bits=1` means all lasting engine state and final states matched.


## stay-controller lab pair (no engine edit)

Build with the normal `build.sh`. The lab kernel `stay_controller` is appended
to the disposable copy of `stream.metal` so it shares the exact stock mix/norm
helpers; it replaces the attention-side controller stages of each plain
one-token bank visit (24 per token: 3 residual/message mixes, optional global
pair_norm, 3 controller downs, 3 controller ups, 3 input rms norms) with one
dispatch of 4 groups x 768 threads and 3 or 4 bounded grid barriers. The
state buffer has sticky `failed`/`timeouts`; `IX_SPIN_LIMIT` overrides the
default 10000 poll limit.

Pair (width 1; ids26/ids1168 are in build/):

    IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
      $PWD/probes/megakernel/ix-metal/cut-check/build/cut MODEL \
      $PWD/probes/megakernel/ix-metal/cut-check/build/ids26 1 pair 40 0 1 stay-controller

and same with `ids1168`.

Tiny spin failure test (same command mode `failtest`; `IX_SPIN_LIMIT=0` makes
the next chain time out; prints counters, then redoes the whole token from the
same position and compares keys/values/history/generated/token/finalState):

    IX_SPIN_LIMIT=0 IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
      $PWD/probes/megakernel/ix-metal/cut-check/build/cut MODEL \
      $PWD/probes/megakernel/ix-metal/cut-check/build/ids26 1 failtest


## Prompt pairs: gemm_prompt32 tile shape and prompt chunk 512

Build (CPU only, one build core):
    taskpolicy -b nice -n 19 env SWIFT_JOBS=1 bash probes/megakernel/ix-metal/cut-check/build.sh
    taskpolicy -b nice -n 19 env SWIFT_JOBS=1 CUT_CHUNK512=1 CUT_OUT=build/chunk512 bash probes/megakernel/ix-metal/cut-check/build.sh

Arithmetic limit [S]/[M]: gemm_prompt32 is called on six matrices per visit
(wq_du 3072x2304, wk_dv/wv_dv 1024x2304, wr_du 384x2304,
gate_attn 3072x2304, wo_ud 2304x3072) for 48 visits and 256 tokens:
329,772,957,696 MACs = 659.5459 GFLOP. Own matrix probes: simdgroup 8x8
fp16/fp32 ~15.6 TFLOP/s [M] (probes/results/CLEAN.md; clean/mma), bf16
simdgroup 12.95 TFLOP/s [M] (METAL-UNDOC.md). Arithmetic floor: 42.28 ms at
15.6, 50.93 ms at 12.95; measured 69.26 ms at pos 9728 (costs.csv) is 64% or
36% above, not within 15%.

Form 1, prompt-tile64: new `gemm_prompt8x64` instantiation of the same
gemm_chains template, R=8 rows x T=64 tokens, 16 chains, 512 threads. Partial
sums: 16 * (8/8) * (64/8) * 32 * 8 = 32,768 B, exactly the M4 32 KiB
threadgroup limit [M GPU.md, S Apple Metal Feature Set Tables]. Weights are
reused across eight token tiles instead of two; chains and bits unchanged.
Limit sources: Apple feature tables M4/Apple9 1024 threads and 32 KiB
threadgroup memory (cited in probes/flame/row-lab/README.md); device probe
probes/results/GPU.md GAP-GPU-09; MSL simdgroup_matrix 8x8 only
(METAL-WEB.md/METAL-STATIC.md); MLX gathered quantized dispatch 16x32x32 and
threadgroup staging (mlx quantized.cpp:2200-2205, fp_quantized.h:1719-1773,
via row-lab README). ix-astra rowpair kernels untouched.

Form 2, chunk512 (paper): scratch per token 2,668,544 B (tiles bound grows
for 696 records), x512 = 1,366,294,528 B = 1.366 GB; current 1 GiB guard
clamps chunk to 402, lab raises guard to 2 GiB. KV ring must be window+chunk
= 1536 rows (common.h RING=1536), keys+values at cap 11000 = 612,106,240 B
(583.75 MiB), +40 MiB over chunk 256. Stock plan_experts/plan_rowpair use
slots[32][128] = 16 KiB = 32 words x 8 tokens = 256 tokens; 512 needs 64
words = 32 KiB plus need[4] 64 B > 32 KiB. Lab copy uses one presence bit per
(token, expert): bits[16][128] = 8 KiB = 16 words x 32 tokens = 512 tokens,
recovers token/slot in token order, same tile plan order and bits. Device
working set 51.84 GiB [M], total resident estimate ~24 GB fits.

Run (MODEL and PROMPT set by coordinator; PROMPT is far10k.ids, 10000 tokens;
positions 0 and 9728; one stock warm step after each 3 s / 6 s rest before a
pair; CUT_READ defaults to last 256 prefix tokens):
    for pos in 0 9728; do
      IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
        probes/harness/ixprobe FL-prompt-tile64-$pos --repeat 2 --timeout 240 --lease gpu,mem -- \
        env IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
        $PWD/probes/megakernel/ix-metal/cut-check/build/prompt "$MODEL" "$PROMPT" 256 4 $pos prompt-tile64
    done
    for pos in 0 9728; do
      IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/chunk512/ix.metallib \
        probes/harness/ixprobe FL-prompt-chunk512-$pos --repeat 2 --timeout 240 --lease gpu,mem -- \
        env IX_STOCK_CHUNK=256 IX_REST=6 IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/chunk512/ix.metallib \
        $PWD/probes/megakernel/ix-metal/cut-check/build/chunk512/prompt "$MODEL" "$PROMPT" 512 4 $pos chunk512
    done
