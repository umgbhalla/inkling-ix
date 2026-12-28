# Split attention by existing chains

This probe tests whether wider score and value dispatches make up for extra barriers and device traffic. Shapes, positions and test thresholds below are [S]. The probe uses 24 physical Instruct layers once each, with 20 local and 4 global visits. Both members of a pair include the real packed matrix projections and output convolution. Inputs, prior history and caches are synthetic. The visit mix matches the model ratio, but each visit is independent.

| Control | Trial |
|---|---|
| Original early gate and attention_all | Early gate, prepare, scores, values, join |
| Gate beside ungated attention, then apply_gate | Prepare, gate beside scores, values, join with gate |

The preparation kernel is the original attention_all prefix. It writes the current KV row once per KV head and stores query and distance bias. A barrier makes those rows visible. Score and value dispatches each have 96 groups of 64 threads. Every SIMD group keeps a complete chain, starting at first + chain and advancing by 8 through the current position. No positions are regrouped. The original KV owner writes the same BF16 values that the fused kernel holds locally. The join folds the 8 chain sums and value vectors in ascending order, then performs the original sink and gate calculation. The late-gate trial needs no separate apply stage.

Each run starts with 12 untimed-for-comparison slices. GPU timestamps for all commands count against the budget. At each position and for each comparison, exclude 2 warmup pairs and measure 6 more, alternating order. Report (control - trial) / 24 in microseconds per visit. At position 1196 require at least 6 us in both orders. Position 1433 crosses the 1280-row local ring, while positions 700, 300 and 57 test shorter contexts. An engine trial would need at least 0.25 ms/token at long context and at most 0.05 ms/token lost below the crossover.

Each pair compares projections, q, current KV, changed history, global scores, final attention and projected output. An extra untimed reference copies local scores after the original threadgroup barrier for byte comparison. The reference and both schedule variants use separate work regions for the two sides of each pair. Any mismatch aborts. No speed conclusion is valid on mismatched bytes.

The coordinator runs these from the repository root with the GPU lease.

```sh
bash probes/megakernel/ix-astra/chains/build.sh
probes/harness/ixprobe MK-astra-chains --repeat 2 --timeout 60 --lease gpu,mem -- probes/megakernel/ix-astra/chains/chains
```

## Reject both schedules

Coordinator receipts are in `probes/results/clean/MK-attn-chains`. Both runs were clean. All 160 pairs matched, including warmups, and all 20 extra score checks passed [M]. Total GPU seconds per run were 0.676 and 0.677 [M]. The table shows pooled median savings in us per visit [M]. Negative values mean the trial was slower.

| Position | Split run 1 | Split run 2 | Combined run 1 | Combined run 2 |
|---|---|---|---|---|
| 57 | -7.74 | -7.45 | -12.02 | -12.64 |
| 300 | -10.74 | -5.78 | -10.83 | -11.01 |
| 700 | -13.73 | -16.55 | -16.83 | -25.26 |
| 1196 | -20.55 | -18.70 | -25.02 | -23.21 |
| 1433 | -16.92 | -17.58 | -21.03 | -24.33 |

At position 1196 [S], extrapolating across 48 visits [S] gives an added 0.90 to 0.99 ms/token versus the original or 1.11 to 1.20 ms/token versus gate overlap [E]. Every order median was negative. Extra traffic for bias, scores and partial values, and additional barriers are plausible costs. These measurements do not isolate the cause.
