# Matrix attention in short verification steps

**Reject as a standalone change.** Both clean runs missed the 2.0 ms/check [S] minimum in at least one order at each verification width. The single-token path passed its allowed loss of 1.0 ms [S]. The candidate matched itself across widths and changed output bits versus the current engine. Treat it as a numerical change, L4 [S]. The experiment did not measure model quality.

Receipts are in `probes/results/clean/MK-astra-matrix`. All table numbers are [M], in ms for the work of 48 visits [S]. A positive saving favors the matrix kernel. Each row compares the two schedules in both orders, with 8 pairs per order [S].

| Run | Width | Position | Original | Matrix | Original first saving | Matrix first saving | Changed output words vs original |
|---|---|---|---|---|---|---|---|
| 1 | 4 | 1152 | 3.877 | 2.312 | 1.447 | 1.663 | 27 |
| 2 | 4 | 1152 | 3.954 | 2.262 | 1.655 | 1.713 | 27 |
| 1 | 8 | 1152 | 4.094 | 2.158 | 1.871 | 2.009 | 58 |
| 2 | 8 | 1152 | 3.985 | 2.097 | 1.885 | 1.934 | 58 |
| 1 | 1 | 1280 | 3.047 | 2.548 | 0.419 | 0.551 | 7 |
| 2 | 1 | 1280 | 2.958 | 2.557 | 0.420 | 0.520 | 7 |

The probe repeats a slice of 5 local and 1 global visits [S]. It scales GPU time to the model visit mix. The changed-word counts refer to the actual slice. Total GPU time was 0.481 and 0.437 s [M]. The measured matrix cost at width 8 was 43.69 to 44.96 us/visit [M].

- Chunk timing includes both history saves and either the current padded attention_chunk or the unmodified attention_b2. Both start with KV, Q and bias already prepared. Count query improvements separately.
- Single-token timing compares attention_all against kv_store beside the wider query_chunk, a barrier, then history saves beside attention_b2. It excludes the projection stage and its potential gate overlap.
- Each comparison uses synthetic bounded inputs, separate caches, warmups, concurrent command encoders, and barriers after each visit. No full model or drafter ran.

## Width and cache checks

Each of 35 cases per run [M] executes the batch and replays each token alone in chronological order. At widths 4 through 8 [S], starts 0, 1020, 1152, 1276, 1280 and 1367 [S] cover short prompts, the bias cutoff and wrap. The remaining cases end at 32767 [S]. All comparisons passed for the attention output, query, active bias, current KV and history [M]. The sequential reference has different finite values in future rows until the incoming tokens overwrite them. Both paths run the real KV store and query preparation. The matrix kernel ignores the scratch score output. Width identity is tested for the matrix path only.

Absolute key blocks preserve chain ownership when a query moves inside a batch. The implementation loads full aligned blocks. A future host must provide safe padding through the last physical block of each global cache and must not allow masked future rows with non-finite values. The probe uses aligned allocations. If a batch straddles an algorithm cutoff, select the algorithm by absolute token position to keep each token independent of batch width.

## Plain exponential range

For the tested Instruct checkpoint, the largest relative projection column norm across all layers was 2.00338 [M]. The stress inputs use the strongest columns of local layer 9 and global layer 23 [M]. Query and key are parallel at the clip limit, V concentrates in one component, and the relative vector aligns with that column. The last token at position 32767 [S] reached scores 61.255 local and 69.869 global [M]. Outputs were finite at every tested width.

Using the clip limits from common.h and attention.metal, relative BF16 factor 1 + 1/256 and maximum tau 1 + 0.1 log(4) [S], an estimated score bound is (512 / sqrt(128) + 8 x 2.00339) x tau x (1 + 1/256)^3 = 70.60 [E]. Adding log(32768) and log(11.36) for the number of positions and value magnitude gives 83.43 [E], below log of the largest finite FP32 value, 88.72 [S]. This is a range estimate for this checkpoint, excluding a formal error bound for the implementation. Ordinary rounding still loses precision. Do not extrapolate to the full model context or other weights.

## Reproduce

Build against the wider query implementation. The coordinator runs the GPU command under the lease.

```sh
bash probes/megakernel/ix-astra/matrix/build.sh
probes/harness/ixprobe MK-astra-matrix --repeat 2 --timeout 60 --lease gpu -- probes/megakernel/ix-astra/matrix/build/matrix
```
