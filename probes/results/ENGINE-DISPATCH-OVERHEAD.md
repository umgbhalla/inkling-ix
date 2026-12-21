# ENGINE-DISPATCH-OVERHEAD — empty-kernel floor and rejected attention cache variant [M]

Date: 2026-12-22. Owner: ix-metal. GPU: Apple M4 Max (40-core GPU, 546 GB/s nominal).

## Empty dispatch floor [M]
`empty_kernel` (same `empty_k` body, no memory traffic), 100 reps in one encoder with buffer
barrier, median GPU time:
```
threads/groups   -> per dispatch
32 / 1           ->  2.86 us
768 / 1          ->  3.13 us
256 / 24         ->  3.31 us
32 / 576         ->  4.76 us
32 / 1152        ->  6.82 us
64 / 1152        ->  9.19 us
32 / 2304        -> 10.28-10.57 us
128 / 576        ->  8.33 us
128 / 50015      ->149.96 us
32 / 200058      ->292.92 us
```
Implications:
- `head_screen5f` (200058 groups x32) has ~293 us of raw group-dispatch floor and reads
  ~317 MB/0.658 ms = 482 GB/s (~88% of nominal bandwidth); 4-rows/group (128 threads) does
  not help (hash-equal 959.8 -> 969.7 us, 0.990x, `METAL-perf2-head4-kernel-ab`).
- `wo_conv` (2304 groups x32) has a 10.5 us dispatch floor per call; measured 32.3 us/call
  reads 14.16 MB (cols=3072) = 438 GB/s. Halving groups via 2 channels/group was already
  neutral (ENGINE-ATTN-OPT); memory time dominates.
- dense gemv stages ~1.58 GB/3.215 ms = 493 GB/s and expert_nvfp4 3.93 ms are likewise
  weight-bandwidth bound; single-group stream kernels (rms_norm/pair_norm/attn_res) are
  latency/instruction bound on one core, which is why the attn_res broadcast change helps.

## Rejected attention_all bf16 shared current-token caches [M]
Replacing `threadgroup float qcur/kcur/vcur[128]` with aligned `ushort` (bf16) storage + widen
vector loads, caching `kbits/vbits` to avoid duplicate clip/sqrt recomputation for ring writes:
outputs hash-equal, 43.37 -> 44.67 us and 42.46 -> 43.75 us (**0.970-0.971x**, slower);
`METAL-perf2-attn-bfshared-kernel-ab`. Reverted; widen conversions cost more than the shared
traffic saved.
