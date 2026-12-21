```text
id:         R-ANE-01
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    —
produces:   Light Core ML ANE matmul peak measurement and routing observations
acceptance: Shape × dtype × API table with n≥5 [M] (full sweep still open)
branch:     pk/R-ANE-01
```

## Findings
- Core ML tooling works: temp python3.12 venv with coremltools 9.0 + numpy 2.5.5; `xcrun coremlcompiler` available [M].
- Compute plan (`MLComputePlan`) shows fp16 matmul routed to ANE under ALL/CPU_AND_NE only for M≥128 (K=2304,N=1152); M≤64 and decode-shaped M=1 are preferred CPU [M].
- Light timing (p50): 1×2304×1152→1152 ALL 1.153 ms (~5.3 TFLOPS); 1×2304×3072→3072 ALL 6.862 ms (~6.34 TFLOPS), CPU_AND_NE 6.556 ms (~6.64 TFLOPS) [M]. IOReport confirms ANE energy 4171 mJ during 1 s of matmul predicts [M].
- Int8, batch/shape sweep and n≥5 repetitions are not done; peak is single-matmul Core ML observed, not a full ANE peak characterization.
- Details: `probes/results/ANE.md`, `probes/results/private/ANE.raw.txt`; probe `probes/prv/ane_probe.py`.
