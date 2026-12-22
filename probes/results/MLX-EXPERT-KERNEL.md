# How MLX multiplies many tokens with the experts

Read from ml-explore/mlx, main branch, 2026-12-22 [S]: `quantized.cpp` (gather_qmm_rhs), `fp_quantized.h` (fp_gather_qmm_rhs), `steel/gemm/mma.h`.
Nothing here was run. [tomascupr](https://github.com/tomascupr/inkling-mini-mac-longctx) measured about 10.5 TFLOPS for it on an M4 Max 40-core GPU, with 2,048-token steps [S].

| | MLX | Ours, 16 users (split chains) |
|---|---|---|
| Used when | sorted by expert, at least 4 users per expert on average | tiles of 2, 4, 8, 16 users |
| Tile | 16 users x **32 rows**, 32 columns at a time | 16 users x 16 rows |
| SIMD groups | 2, each makes 16 x 16 results | 8, each makes 16 x 16 partial results over 1/8 of the columns |
| Unpacked weights | **once into threadgroup memory**, each SIMD group reads its half | in registers, by each SIMD group for its own columns |
| Inputs | copied to threadgroup memory, **shared by both SIMD groups** | read from the buffer by each SIMD group |
| Number format of both | input type, BF16 here. Sums in fp32 | fp32 throughout |
| Order of additions | one chain over all columns | 8 chains, then added in order |
| Barriers | 2 per 32 columns | 1 at the end |

## What follows

- **MLX rounds each unpacked weight to BF16.** Code x scale x layer factor does not fit in 8 bits in general. So "official weights" there means rounded once more when read. Ours keeps fp32.
- **A format-aware variant without that loss [E]:** a 4-bit code has 2 significant bits and its scale 4, so code x scale needs at most 6 and fits BF16 exactly.
  Multiply with that, and apply the layer factor once to the finished sum. That removes one rounding per weight and halves the space for unpacked weights.
  It gives other bits than today, so the one-token kernel must change with it, with a proof and a loss test. Range checked over all 4,064 products of a code and a finite scale: they need 6 bits and lie between 2^-10 and 2,688, so BF16 **and FP16** hold every one exactly. No Lean proof yet.
  **Tested by ix-astra: 23 of 73,728 real outputs change after rounding [M]. Parked while the same bits come first.** The inputs are not all BF16 either, so only the weights could use the short format.
- Both formats reach the same peak on our matrix units (15.6 TFLOPS [M]). A gain can only come from less space, fewer loads and less unpacking.

## Longer steps are not the main lever

ix-astra regrouped 2,048 real tokens [E from measured routes]. Steps of 2,048 instead of 256 tokens save 6% of the issued arithmetic and 27% of the requested weight bytes.
So first raise the arithmetic rate of the kernel itself, then lengthen the steps.
