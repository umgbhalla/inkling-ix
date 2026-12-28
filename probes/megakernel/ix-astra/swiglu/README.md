# Reject the fused SwiGLU projection

The probe compares the original expert projection followed by SwiGLU against a dedicated first projection. The build copies the arithmetic through the shared parts barrier from engine/kernels/moe.metal. The new tail folds each pair of adjacent rows in order, rounds each sum to BF16, and computes the same activation. The second projection is unchanged.

The test uses the real Instruct checkpoint at NVFP4 layer 0 and MXFP8 layer 21 [S]. Each format covers 16 disjoint sets of 8 experts, all 128 experts and 4608 groups per dispatch [S]. Slot weights and activation inputs are synthetic. The engine quantisers prepare the input outside timed pairs. Each pair checks 16 x 9216 activation floats [S]. The first 2 pairs per format warm up, then 24 pairs alternate order [S].

Coordinator receipts are in `probes/results/clean/MK-swiglu-w13`. All 104 pairs matched byte for byte [M]. Both runs were dirty due to outside CPU load. All times below are measured savings in us per visit [M].

| Run | Format | AB | BA | Pooled |
|---|---|---|---|---|
| 1 | NVFP4 | 0.703 | 0.977 | 0.861 |
| 1 | MXFP8 | 1.781 | 1.839 | 1.793 |
| 2 | NVFP4 | 1.073 | 1.264 | 1.225 |
| 2 | MXFP8 | 1.315 | 1.616 | 1.411 |

Reject below 1.5 us in either order [S]. NVFP4 fails in both runs. MXFP8 fails in the second. Weighting the pooled medians by 44 NVFP4 and 4 MXFP8 visits [S] gives 0.045 and 0.060 ms/token [E]. GPU clock was unrecorded. A slow baseline relative to the engine is a reason to check warmup, not proof of a clock change.

From the repository root, the GPU coordinator can reproduce with

```sh
bash probes/megakernel/ix-astra/swiglu/build.sh
probes/harness/ixprobe MK-swiglu-w13 --repeat 2 --timeout 60 --lease gpu,mem -- probes/megakernel/ix-astra/swiglu/pair
```
