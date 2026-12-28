# cut-check: variants for check steps on main engine/

Build against `engine/` (main) with:

    taskpolicy -b nice -n 19 bash probes/megakernel/ix-metal/cut-check/build.sh

The metallib includes stock main kernels plus:
- `lane_step_wo_conv`, `gemm_step_wo_conv`: `wo-conv-check` folds output projection,
  conv_static and save_history into one kernel for 2..8-token checks.
  Run: `cut MODEL IDS WIDTH pair 40 0 1 wo-conv-check`.
- `head_screen_matrix`: `head-matrix` runs the matrix-form 5-bit head screen for
  widths 4/8, followed by reduce, compact, gather+fallback and pick side by side
  with separate per-token buffers. Run:
  `IX_LIB=$PWD/probes/megakernel/ix-metal/cut-check/build/ix.metallib \
   $PWD/probes/megakernel/ix-metal/cut-check/build/cut MODEL IDS 4 pair 40 0 1 head-matrix`
  and same with WIDTH=8. The pair line is preceded by
  `HEADMATRIX width=... counts=... fallback=...` with count and fallback per token.

Meanings: `PAIR ... AB_saved/BA_saved` are median full-step GPU savings in ms;
`same_bits=1` means all lasting engine state and final states matched.
