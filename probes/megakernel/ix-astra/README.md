# Move the attention gate beside attention

This tests single-token decode through the fused attention path. It excludes chunks, multi-owner decode and the long global block join. The two schedules use the same concurrent encoder and buffer barriers as Engine.swift. Each vertical bar represents a barrier.

```
A   projections + gate | attention_all       | windowed_wo |
B   projections        | ungated + gate      | apply_gate | windowed_wo |
```

The gate reads the normalized query input. Only the final product in attention_all reads the gate. The build copies that kernel through the sink calculation and writes the original float intermediate to the attention output. The extra pass multiplies in place and applies the original BF16 rounding. All reductions, the packed row permutation, the raw tail and the output convolution stay in engine code. The extra dispatch and barrier may consume the saving. Concurrent dispatch permits overlap but does not guarantee it.

## Cost before timing

- The local Instruct receipt gives 538,912,512 bytes [M] for gate weights including row maps over 48 visits [S]. Each matrix uses (2 x rows - packed / 2) x cols + 8 x rows bytes [S]. At 510 GB/s [S, step graph model] this costs 22.0 us/visit [E] and stays in both schedules.
- Previous KV rows need at least 11.21 MB and 206.90 MB of distinct data [E] at positions 57 and 1199 [S]. Count 4096 bytes per row across 40 local and 8 global visits [S]. Sharing the link with the gate costs at least 0.46 and 8.45 us/visit [E] if the rows are cold. Repeated head loads can add traffic.
- With attention at 17.8 or 77 us [M, prior step graph reader, nearby positions], gate startup at 6 us and apply at 4 us [E], optimistic savings are 48 x (22 + attention - max(attention, 28 + KV time) - 4) us [E]. That gives about 0.35 or 0.86 ms/token [E]. Neither estimate includes scheduler interference.

## Reproduce

Run from the repository root. The runner needs the installed Instruct model and matching packed receipt. Only the GPU coordinator runs the second command.

```sh
bash probes/megakernel/ix-astra/build.sh
probes/harness/ixprobe mega-gate-astra --repeat 1 --timeout 60 --lease gpu,mem -- probes/megakernel/ix-astra/gate
```

Use the clean receipt only. The inputs, prior cache and history are deterministic synthetic data. All weights are from the actual checkpoint. Each sample times the attention slice across the full visit order on the GPU. Inputs do not propagate between visits. Each schedule has separate state. The test checks every written scratch region, global scores, current KV rows and changed history regions after each pair. A mismatch aborts. Exclude negative warmup indices. Reject each context if either order has median savings below 0.20 ms/token [S, step graph kill rule]. A pass still needs an end-to-end decode check.

## Provisional results

The coordinator ran the probe under `probes/results/clean/MK-gate-overlap`. Despite the directory name, both metadata files mark the runs dirty due to an outside process at 100% CPU [M]. Across 40 pairs including warmups [M] all checked bytes matched. The table gives paired savings per token in ms. All values are [M].

| Run | Position | AB median | BA median | Pooled median | Total GPU time for run (s) |
|---|---|---|---|---|---|
| 1 | 57 | 0.362 | 0.283 | 0.329 | 0.276 |
| 1 | 1199 | 0.342 | 0.303 | 0.335 | 0.276 |
| 2 | 57 | 0.347 | 0.283 | 0.324 | 0.277 |
| 2 | 1199 | 0.344 | 0.251 | 0.288 | 0.277 |

Keep for a clean engine comparison. The short-context estimate is 13.72 ms [M, GPU-SLOW-PHASES.md] minus about 0.30 ms [E], or 13.42 ms and 74.5 tokens/s [E]. The longer context does not show the optimistic increase. Contention or scheduling could explain that difference. No counters here distinguish them.

## Unapplied patch audit

`gate-overlap.patch` targets main at `e5f8ad5`. All source references and sizes below are [S]. The patch leaves the public `attention_all` entry point and its buffer layout intact. The two specializations share a single kernel body. The probe instead copied the original prefix, so the compiled patch needs its own bit test. No engine file was changed.

| Path | Schedule and reason |
|---|---|
| Packed plain step, prelude, core passes and coda | Split for a single active token with no owners array and both new pipelines. The normalized query input stays live through the gate multiply. Later passes use the first input stream after control and normalization, just as before. |
| Local attention, including positions at or above 4096 | Split. The ring bounds the window to 1024 and the kernel keeps absolute distances. |
| Global position through 4095 | Split. A single attention group per head computes the result. |
| Global position from 4096 | Original early gate and blocks then join. The join already consumes the gate. Running apply as well would gate twice. |
| Single-token prompt, copy or prepared verification | Same eligibility as a plain step. The drafter reads residual slots and final state after the visit barriers. |
| Multi-token prompts and verification | Original early gate, store and query, chunk or scalar attention, then projection. The stride and batch GEMM are unchanged. |
| Together, even with one owner | Original path. A mixed owner list may require both attention_all and attention_join. The encode position here is a placeholder. |
| Missing packed table or either new pipeline | Original schedule. No measured speed claim for raw weights. |

### Readers and writers

- Engine.swift lines 137-138 allocate disjoint scratch regions. Binding advances each by the token stride at lines 263-270. The normalized input is separate from both. The arena starts zeroed.
- `gate` has exactly one producer per visit and token. The projection at line 431 or its deferred equivalent uses the dense dispatcher at lines 342-371. It can use windowed, gemv, gemm_step, gemm_thin, gemm_prompt or gemm. The deferred path uses the same dispatcher.
- In the original schedules, attention_all, attention_join, attention_chunk, attention_chunk_compact and the scalar attention fallback read `gate` and write final `attn`. See attention.metal lines 169-172, 297-300 and 504-507 and attention_far.metal lines 237-240. attention_blocks declares both bindings but accesses neither. It writes block parts. The join reads those parts.
- In the split schedule, attention_ungated writes `attn` without reading the gate. Its unused gate argument is bound to the normalized input. Concurrent gate projection reads that same input and writes `gate`. After the buffer barrier, apply_gate is the sole reader of the intermediate. It reads `gate`, reads and replaces each distinct float vector in `attn`, then another barrier precedes the output projection. Profile mode ends the encoder at each barrier.
- Final `attn` readers are windowed_wo or wo_conv at Engine.swift lines 448-455, the together and chunk output GEMMs at lines 559 and 613, and the trace callback in main.swift lines 103-107 after GPU completion. No reader can see the intermediate before apply_gate. Drafter.keep reads residual slots or the final normalized output at Engine.swift lines 781, 793 and 818. Drafter.swift has its own MLP gate in a different arena. The router writes zeta, ids and gamma.
- Adversarial cases for a future engine test include a wrapped local ring, global positions 4095 and 4096, a mixed owner list with a long global join, a single-token verification tail after a rejected draft, and a missing packed receipt. Compare trace bytes, generated IDs, KV and history against main. Reject on any mismatch or clean paired median gain below 0.20 ms in either order at the target contexts.

### Another read

For a long global step the same gate projection could run beside attention_blocks and use its existing barrier before attention_join. This needs no new apply dispatch. For a different heavy matrix, wv_dv could in principle run beside key and query scoring. Today attention_all immediately reads vraw with kraw, updates history, and normalizes the current value before scoring. Deferral would require splitting the kernel, spilling scores and carrying the current value correctly. The packed value matrix plus map totals 180.58 MB/token [M], only 0.354 ms at the assumed link rate [E] before any extra traffic. The output projection needs gated values immediately. The first expert projection needs routed IDs, and the second needs the quantized activation. None can just move across a barrier.

## Coordinator engine checks supersede the projection

The coordinator's separate build exercised `attention_ungated` and `apply_gate` in `MK-gate-engine-bits2/run-1.out` [M]. Generated text matched for short and long prompts with drafting enabled and disabled. The first bits receipt shows only the original attention path in its profile. Equal text alone does not establish equal intermediate state.

The speed receipt `probes/results/clean/MK-gate-engine-speed/run-1.out` was marked clean. Grouping paired GPU times by which version ran first gives these medians in ms/token, baseline minus trial [M].

| Prompt tokens | Baseline first | Gate first |
|---|---|---|
| 26 | -0.64 | +2.14 |
| 1168 | -0.60 | +0.93 |

**Hold the patch.** Both baseline-first groups miss the required threshold. The run-order effect is larger than the projected gain. A clean harness flag cannot resolve it. A comparison alternating schedules within a loaded process would reduce launch and warmup differences.

The second bits receipt also records STATE_EQUAL for 26 and 1168 steps [M]. The coordinator reports a short-context fast subset at about 13.63 versus 13.26 wall ms/token [M]. The speed receipt has no GPU clock samples, so the full paired data above remain important. The profile supports a schedule benefit within the selected stages. Subtracting projection, attention and apply times gives (2.671 + 0.533 + 0.760) - (1.801 + 0.358 + 1.344 + 0.157) = 0.304 ms [M, MK-gate-engine-bits2]. This is a profiled stage difference.

### Update after the rested runs

All runs counted, `MK-gate-engine-short` and `MK-gate-engine-long` [M]. The advantage survives both orders in these reruns. This replaces the earlier hold for run-order reversal. Both receipts still have clean=0 from outside CPU load, so the result remains provisional. The last columns report median paired wall savings in ms/token [M].

| Prompt tokens | Pairs | Baseline wall | Gate wall | Baseline first | Gate first |
|---|---|---|---|---|---|
| 26 | 6 | 13.64 | 13.20 | 0.440 | 0.350 |
| 1168 | 4 | 16.38 | 16.01 | 0.245 | 0.455 |
