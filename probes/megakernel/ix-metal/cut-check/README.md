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
