# Attention for verification chunks

The clean long-position profile in `MK-check-profile-late/run-1.out` shows 4.337 ms at width 4 and 4.402 ms at width 8 [M] for attention plus two history saves. This stage follows the KV store and query kernels. It excludes their cost.

Positions, shapes and thresholds in the protocol are [S]. The production short grid launches 24 groups per token and only 8 pass the guard. Each active group handles 3 query heads with the same KV head. It computes scores, materializes them on device and reads them again for the weighted sum. The score and value work along each of 8 chains grows with context. Similar timings at different widths alone cannot identify the bottleneck.

| Trial | Change |
|---|---|
| attention_chunk_compact | Existing compact launch, same kernel body |
| device_three | Compact single-block kernel, device scores, 3 heads per group |
| shared_three | Same, mirror scores to threadgroup memory for the second pass |
| shared_one | Separate heads, threadgroup scores and more active groups |

The variants keep the device score writes, ascending chain reductions, single-block join arithmetic, gate and BF16 rounding. Shared storage covers up to 1536 active positions. Longer global contexts require the original kernel. Local attention wraps at 1280 and keeps the original 1024-position window.

The probe compares all active scores and outputs plus history and padding at widths 4 through 8 at position 1152. It also checks short text, the bias cutoff and ring wrap. Inputs and caches are synthetic. Both schedules include the history saves. Each timed command repeats 5 local and 1 global visits 4 times and scales the GPU duration to 48 visits. Thus each number is a projection of a stage cost, not a full verification. Alternate orders after warmup. Require a gain of 0.50 ms per check in both order medians and no mismatched bytes.

```sh
bash probes/megakernel/ix-astra/chunk/build.sh
probes/harness/ixprobe MK-astra-chunk --repeat 2 --timeout 60 --lease gpu -- probes/megakernel/ix-astra/chunk/chunk
```

## Results

Both runs of `probes/results/clean/MK-astra-chunk` were clean and all byte comparisons passed [M]. The table gives the pooled median paired savings in ms normalized to a check [M]. Negative values mean slower attention.

| Candidate | Width 4 run 1 | Width 4 run 2 | Width 8 run 1 | Width 8 run 2 |
|---|---|---|---|---|
| shared_one | 0.625 | 0.613 | -0.162 | -0.156 |
| device_three | -1.795 | -1.745 | -2.032 | -1.993 |
| shared_three | -1.904 | -1.854 | -2.051 | -2.054 |

Only shared_one at width 4 crossed the 0.50 ms threshold in both orders in both runs [M]. Compact alone missed the threshold. At width 8 keep the original [M]. Widths 5 through 7 were checked for equality only [S]. No saving is attributed to those widths. The shared kernels retain the original score writes, so this test measures reuse rather than removal of the score buffer.
