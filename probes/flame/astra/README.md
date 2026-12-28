# Plain-step candidates in Cut

The host is a local copy of `probes/flame/cut` in pair mode. Each switch
modifies an isolated copy of the engine host at build time. The Metal
library includes stock kernels with their original flags. The runtime
switch is off for the stock arm, the prompt and the intervening warmups.
No engine file is changed. The test baseline is main at `14f6b62` [S].

## Candidate paths

| Switch | Changes for one token [S] | Expected candidate calls [S] |
| --- | --- | ---: |
| fold | Normalize the residual stream and messages inside their producing kernels | 44 attn_res_pair and 44 message_pair |
| mlp-fold | Diagnostic restricted to MLP controllers | 24 attn_res_pair and 24 message_pair |
| r2u3, r2u4, r2u6 | NVFP4 reads each input vector once per pair of rows with loop unroll 3, 4 or 6 | 88 |
| mx | A SIMD group owns each 32-element MXFP8 block in both quantizers | 8 |

In the full fold, banked local attention duplicates the normalized stream
into the even halves of pairs 0, 2 and 3 [S]. The main message mix supplies
the odd halves of pairs 0 and 1, and the KV message mix supplies the odd
halves of pairs 2 and 3 [S]. All writes within the stage are disjoint.
The MLP residual mix writes pair 1's even half before the controller down
projection. Banked global attention retains the original attention-side
pair norm for its distinct streams. The MLP side still uses its saved
message. Both new pipelines must support 768 threads per group [S].

The original `pair_norm` matched separate multiplication and addition on
all 32 GPU witnesses, and the corresponding microprobe matched all 96 sites
[M, FL-astra-witness]. That run had competing CPU load and is used only
for bit selection. The generated shader disables contraction inside the
normalization loop. The residual dot products and source-ordered FMAs use
the stock compilation flags. The separate normalization halves still
fold the original 8 partial sums in order [S].

The NVFP4 variant maps each group to 8 adjacent rows of the same expert.
Each thread updates 2 rows in 8 ordered chains per row. Threads 0 through
7 fold their row in ascending chain order [S]. The scale and signed code
decoder come directly from the engine. MXFP8 uses 128 threads per group
and a single maximum over the same 32 input magnitudes [S]. It changes
neither the scalar rounding nor the dispatch order. The prompt and
multi-token paths retain the stock kernels.

## Safety and timing

Cut compares keys, values, history, generated IDs and final states against
stock. A separate untimed pass also checks the entire scratch prefix through
the MLP output at all 48 visits [S]. This includes the residual slots,
messages, both pair halves, controller outputs, both quantized inputs and
expert rows. The probe checks that the requested kernel dispatch count
is active. A fallback cannot pass as a faster candidate.

Each timed invocation uses the last of 26 prompt IDs, position 25, and
40 alternating pairs [S]. The candidate must match every byte and save
at least 0.020 ms per token in the median of **each order on each of two
clean runs** [S, Trochia request 1474]. Separate winners would still need
a combined test. The competing CPU flag on a receipt disqualifies its
timing.

## Reproduce

Run these scripts in order from the root [S].

```sh
bash probes/flame/astra/stock.sh
bash probes/flame/astra/metal.sh
bash probes/flame/astra/build.sh
```

The GPU coordinator runs each variant with the shared harness [S].

```sh
p=probes/flame/astra/build
for name in fold r2u3 r2u4 r2u6 mx; do
  probes/harness/ixprobe FL-astra-$name --repeat 2 --timeout 90 --lease gpu,mem -- \
    env IX_LIB="$PWD/$p/ix.metallib" "$p/cut" \
    "$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors" \
    "$p/ids26" 1 pair 40 0 1 "$name" || break
done
```

`stock.sh` links the existing packed and head tables beside the local
metallib. It takes the first 26 whitespace-delimited IDs from
`engine/tests/data/prompt.ids` [S]. The original binaries and input have
these SHA-256 digests [M].

```text
cut          e9ef236e0bc1e7de90a0392fa2a3835d8a36576f8266fa4f85538c750fc70a9f
ix.metallib  a3741554940d03ef30bf1fd5be2c5715929d2f4e26b88d78396ce2cc63cafe74
ids26        9b8cd08aa3a82ea14b652f1b5e7c6502577c389bea3ed35e8f1aedaf87728cb1
```
## Receipts

The original run results are in `probes/results/clean/FL-astra-<name>`.
`python3 probes/flame/astra/results.py` verifies active dispatches, visited
scratch, lasting state and metadata. Times in this table are ms per token
[M]. Savings are paired within each order.

| Variant | Run | Stock | Candidate | AB saved | BA saved | Faster |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| fold | 1 | 13.032 | 12.909 | 0.129 | 0.130 | 39/40 |
| fold | 2 | 13.163 | 13.036 | 0.118 | 0.143 | 38/40 |
| r2u3 | 1 | 13.008 | 13.526 | -0.516 | -0.525 | 0/40 |
| r2u3 | 2 | 13.076 | 13.616 | -0.522 | -0.537 | 0/40 |
| r2u4 | 1 | 12.944 | 13.231 | -0.285 | -0.298 | 1/40 |
| r2u4 | 2 | 13.013 | 13.339 | -0.327 | -0.338 | 0/40 |
| r2u6 | 1 | 12.920 | 13.124 | -0.212 | -0.195 | 1/40 |
| r2u6 | 2 | 14.025 | 14.249 | -0.294 | -0.186 | 5/40 |
| mx | 1 | 13.227 | 13.188 | 0.023 | 0.041 | 28/40 |

Keep fold. Drop all two-row unrolls. The second MX run had competing
CPU load of 236.7% and reported 8321 ms GPU time [M]. Its timing is
excluded. A subsequent guard in this probe aborts pair mode after a
single decode command above 50 ms or a cumulative 1900 ms [S], including
the prompt. The above hashes predate that guard. The one clean whole-token
MX run is insufficient on its own under the preregistered rule. The
coordinator selected MX for integration on the independent clean
fixed-visit and width 8 evidence [M] in `../light/README.md` and
`../light/WIDE.md`. The integrated stack needs its own paired test and gate.
