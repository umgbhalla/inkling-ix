# Thin expert kernel (1-4 users per expert) — R2 rows/thread + USERS-specific unroll [M]

Base: main `723dbfd`; local branch `pk/E-THIN`. Files changed: `engine/kernels/moe.metal`
(`thin_rows`, `expert_thin`, `plan_experts` thin-class grid width). No Engine.swift changes.

## Change
- `thin_rows` now computes 2 output rows per thread (`THIN_ROWS=2`, `THIN_TG_ROWS=8` rows per
  32-thread group; planner grid width `H/(4*2)=288` for classes 2/3). Each input float4 is loaded
  once per chain thread and reused across both rows; weight decode and per-row chain order are
  unchanged.
- Outer loops: `unroll_count(4)` for USERS <= 2 (1/2-user tiles), no outer unroll for USERS >= 3
  (3/4-user tiles); chosen from paired sweeps (u0/u2/u4/u6 and R2/R3/R4/R8).
- Exact bytes preserved: TileStudy verifies every intermediate output/poison word; baseline vs
  candidate engine with `IX_CHUNK=8` on greedy-128.ids: HIDDEN_IDENTICAL=0, STATE_IDENTICAL=0.

## TileStudy (greedy-128.ids, start128, 1-2 rounds; paired baseline/variant)
Baseline: all 22.23-22.32 ms, thin2 11.35-11.49, thin4 8.17-8.27, matrix8 8.35-8.44.
Candidate r2split: all **19.25-19.31 ms** (-2.9 to -3.0 ms), thin2 **10.03-10.16 ms**,
thin4 **4.78-5.06 ms**, matrix8 8.40-8.50. r2split6 (unroll6) was 19.55-19.76 all (worse).
Other tested: R4 all ~22.15-22.28, R8 ~26.25, R3 ~20.69, r2u0 ~20.32, r2u4 ~19.56-19.58.
Evidence clean runs: METAL-expert-thin-base, METAL-expert-thin-r2split,
METAL-expert-thin-r2split6, METAL-expert-thin-r2variants, METAL-expert-thin-rvariants,
METAL-expert-thin-bytes. Gain 2.9-3.0 ms clears the 1.5 ms stop bar; target 16 ms not reached.
