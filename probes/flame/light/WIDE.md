# Scoring completed residual inputs early

**Reject this schedule.** It preserved every compared output byte but
failed the minimum saving of 0.25 ms per token in each order [S]. The
following times cover embedding, all 48 visits [S] and the final norm,
with the vocabulary head excluded.

| Clean receipt [M] | Stock ms | Candidate ms | AB saved ms | BA saved ms | Paired median saved ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| FL-wide-res run 1 | 12.622 | 12.876 | 0.211 | -0.526 | -0.152 |
| FL-wide-res run 2 | 12.847 | 12.742 | 0.187 | -0.278 | -0.036 |

Each run used 16 alternating pairs [M]. The first command was stock on
even pairs and the candidate on odd pairs. Compare paired differences
within each order. Subtracting the overall arm medians can give a
different sign. Each timed command uses a single concurrent encoder.

## Schedule and exactness

The stock host records residual input slots, query references and
arguments once. Every later dispatch checks those arguments. There are
52 eligible `attn_res` calls and 44 `attn_res_norm` calls [S]. The other
48 calls are cross-pass messages and use the unmodified engine path [S].

```text
current Q projection + early MLP scores
    -> output projection -> finish MLP scores and combine
current down expert + early next-attention scores
    -> epilogue -> finish next-attention scores and combine
```

The last expert schedules the fixed sources for the final norm. Each early
group computes one source's original 768-thread dot, then folds the 24
SIMD partials in order [S]. A separate score buffer holds its reciprocal
RMS and normalized query dots. The last source, including an optional
attention addition, is always evaluated in the original dependency
position. The finish kernel still reads all source vectors for the ordered
output FMAs. The probe generates the softmax, output and normalization
code from `engine/kernels/stream.metal`. No extra barrier separates the
early work from the projection or expert it accompanies.

In separate correctness runs the host copied each eligible output before
reuse. For each of the first 3 prompt IDs at position 0 [S], all 96
outputs, scratch, keys, values and history matched on both runs [M].
The timing path omits the copies and their barriers. It checks final
state again. This provides no speed or accuracy claim for other layouts
or contexts. Metal warned about a possible uninitialized threadgroup
denominator. Thread zero writes it and all lanes cross the threadgroup
barrier before the read, as in the engine kernel.

## MXFP8 width 8 quantization [S]

The last coda visit of an eight-token prompt supplies the real inputs.
Each lane handles one element and `simd_max` finds the peak in its block
of 32 [S]. Each group has 128 threads [S]. The host poisons the selected
destination in every token's scratch row and compares all of scratch
with the stock result. Timings cover the individual quantizers. They
exclude overlap with the gate projection and other engine work.

| Clean run [M], us per check | Stock | SIMD | AB saved | BA saved |
| --- | ---: | ---: | ---: | ---: |
| FL-wide-mx run 2, down | 8.52 | 3.62 | 4.89 | 4.97 |
| FL-wide-mx run 2, input | 7.54 | 2.57 | 4.94 | 5.01 |
| FL-wide-mx-confirm run 1, down | 8.41 | 3.61 | 4.91 | 4.75 |
| FL-wide-mx-confirm run 1, input | 7.59 | 2.51 | 5.09 | 5.01 |

Both clean receipts matched scratch [M]. The initial FL-wide-mx run 1
had other CPU load of 82.9% and was excluded [M].
Adding the savings for both stages at all 4 MX visits [S] gives around
0.040 ms per check [E] before overlap.

## Reproduce

Build with `bash probes/flame/light/build-wide.sh`. The coordinator
runs from the repository root [S].

```sh
for s in mx res; do
  probes/harness/ixprobe FL-wide-$s --repeat 2 --timeout 90 --lease gpu,mem -- \
    probes/flame/light/build/wide "$s"
done
probes/harness/ixprobe FL-wide-mx-confirm --repeat 1 --timeout 90 --lease gpu,mem -- \
  probes/flame/light/build/wide mx
```

Receipts are under `probes/results/clean/FL-wide-*`.
