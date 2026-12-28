# Move the NVFP4 exponent correction to the scale

This probe uses engine `f68bfb0`. It runs the complete Instruct check at
position 1160 [S] in [Cut](../cut/README.md). A quad serves three or four
users and a pair serves one or two [S]. Both reuse each input across two
rows per thread. Pairing two chains here would either give up that reuse
or double the live accumulators. The [earlier row sweep](../../results/ENGINE-THIN-EXPERT.md)
found that more rows per lane slowed these checks.

## Cost before timing

The counts below come from replaying the actual `ROUTE` records in
`flame-final-check{4,8}-list/run-1.out` for the 44 NVFP4 visits [S].
The time and gap are the prior [check of four](../out/final-check4.txt)
and [check of eight](../out/final-check8.txt) estimates from leaving out
a kernel. Shared work can give a negative gap. The last column charges
one scalar multiply at the measured [FP32 FMA rate](../../results/CLEAN.md)
of 3.97 T operations/s [M]. It estimates the work removed in isolation.
The compiler may already fold the constant. Loads and arithmetic can overlap.

| Width [S] | Grid | Full / short tiles [M] | Cost ms [M] | Gap ms [E] | Fewer multiplies, billions [S] | Equivalent ms [E] |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 4 | quad | 55 / 84 | 1.741 | 0.50 | 0.968 | 0.244 |
| 8 | quad | 199 / 176 | 4.938 | 1.58 | 2.613 | 0.658 |
| 4 | pair | 180 / 576 | 6.918 | 0.23 | 5.267 | 1.327 |
| 8 | pair | 341 / 810 | 10.019 | -0.16 | 8.019 | 2.020 |

Each tile touches 2304 times (2304 + 1152) weights [S] across the two
projections. Moving one factor saves seven multiplies per eight weights
in the source [S]. The quads clear 0.02 ms [S] even if only a tenth of
this arithmetic is exposed [E]. Pairs are close to the bandwidth limit.
Test them separately so a pair regression cannot hide a quad gain.

For a separate prompt probe, the current NVFP4 rowpair kernels for 8 and
16 users [S] share one scale across two pairs of weights per lane. This
change saves three multiplies per four weights [S]. The measured 5252
wide tiles at position 9728 [M] in the earlier 256-token study imply
31.36 billion fewer multiplies [S], equivalent to 7.90 ms [E] before
overlap. The fallback matrix kernel handles two weights per scale per
lane, so it saves one multiply per two weights [S]. These are separate
experiments. No wide kernel changes in this check.

## Why the products agree

Let `h` be the existing half decode widened to FP32 and `s` the rounded
FP32 product of the scale table entry and the expert's outer factor.
Stock computes `(h * 2^14) * s`. The candidate computes
`h * (s * 2^14)` [S]. The inner multiplies only change the exponent.
Both final multiplies therefore round the same real product, including
the sign of zero. The half bits and conversion, FP8 lookup, outer division,
FMA order and serial fold stay unchanged. The smallest nonzero half code
is already subnormal in the original representation. This change adds no
subnormal calculation in FP32.

On Instruct the CPU test spans all 5120 outer factors, 256 table entries
and 16 nibbles [S]. All 20,971,520 products matched as FP32 bits [M].
Nonzero absolute ranges [M] were 7.36994e-8 to 0.152153 for the scale,
0.00120749 to 2492.88 after lifting, and 3.68497e-8 to 0.912921 for the
product. These bounds apply to this checkpoint. A different checkpoint
needs its own range check before relying on this result.

## Reproduce from the repository root

```sh
p=probes/flame/row-lab
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskpolicy -b nice -n 19 uv run --offline --no-project --with numpy python -B "$p/thin_check.py" "$MODEL"
taskpolicy -b nice -n 19 bash "$p/thin-build.sh"
```

The GPU coordinator runs `bash probes/flame/row-lab/thin-pair.sh`.
Append a case such as `quad-8` to rerun only that case. The six cases
use quad, pair or both at widths 4 and 8 [S]. Each starts with the same
last 256 prompt tokens in matrix mode as the recorded list [S]. Earlier
KV rows are zero. Every check uses exact attention and live routing.
The untimed passes compare active tile contents, picks, pipeline changes,
keys, values, history, generated IDs and every last hidden row. Timed
steps run without plan capture or replay. Each process warms up stock
before timing eight alternating AB/BA pairs with a 1900 ms GPU guard [S].
Each case uses two leased processes [S].

## Full checks

All results below are measured [M]. Positive times are savings, in ms
per check. Every state and live plan comparison matched. The four counts
of NV tiles by actual users were 576/180/84/55 at width 4 and
810/341/176/199 at width 8, exactly as in the earlier lists.

| Case | First AB / BA | Second AB / BA | Faster | Clean runs |
| --- | ---: | ---: | ---: | ---: |
| pair-4 | +0.107 / +0.077 | +0.079 / +0.035 | 14/16 | 0/2 |
| pair-8 | +0.294 / +0.123 | +0.106 / +0.061 | 14/16 | 0/2 |
| quad-4 | +0.172 / +0.011 | +0.030 / -0.025 | 9/16 | 1/2 |
| quad-8 | +0.015 / -0.082 | -0.012 / -0.005 | 7/16 | 0/2 |
| both-4 | -0.005 / +0.044 | +0.095 / +0.025 | 10/16 | 0/2 |
| both-8 | +0.023 / -0.068 | +0.105 / +0.078 | 12/16 | 0/2 |
| both-8 rerun | +0.126 / +0.092 | +0.069 / +0.026 | 14/16 | 0/2 |

The runs marked unclean had other CPU work. The coordinator kept the
pair-only change because it saved time in both orders at both widths.
The size of that gain remains uncertain. The quad results vary by order.
The rerun replaced the original `FL-lift-both-8` receipts. The original
medians above were recorded before replacement and confirmed on the bus.

## Prompt comparison

Build with `taskpolicy -b nice -n 19 bash probes/flame/row-lab/build.sh lift`.
The baseline is the pair-only engine `a89efa8`. Both arms read 512 tokens
per full step [S]. The candidate lifts only the NVFP4 rowpair scales for
the 16- and 8-user grids [S]. The host checks that both alternate
pipelines differ from stock and counts 176 substitutions per step [S].
The same 10,000 input IDs [S] are extended by the first 240 [S] from
`engine/tests/data/prompt.ids` to complete the last step.

The coordinator runs these commands with `MODEL` exported and `PROMPT`
pointing at the same input as the earlier row studies.

```sh
bash probes/flame/row-lab/next.sh "$PROMPT" 0 lift
bash probes/flame/row-lab/next.sh "$PROMPT" 9728 lift
```

Each pair starts after a rest and an untimed 64-token stock step [S].
Before each arm, restore all the history and KV rows the step will write.
Compare those bytes and every final residual row with stock. The two
positions have local ring offsets 0 and 512 [S], so neither interval wraps.
Use `report.py` on each `FL-wide-lift-*` directory.

All prompt pairs matched the stock state and ran faster [M]. Both
repetitions at each position had other CPU activity [M]. The receipts
are `FL-wide-lift-0` and `FL-wide-lift-9728`.

| Start [S] | Wide tiles [M] | First AB / BA saved ms [M] | Second AB / BA saved ms [M] | Faster [M] |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 10991 | 5.959 / 5.580 | 6.168 / 5.862 | 8/8 |
| 9728 | 10980 | 6.036 / 6.987 | 6.602 / 6.053 | 8/8 |

## Engine choice

After the prompt comparison, the coordinator chose to share the same
scale calculation across all NVFP4 expert kernels. The engine uses
`e2m1_raw` and `nvfp4_scale` in the plain kernel, both thin grids, both
fallback matrix grids and both rowpair grids. This removes the pair-only
switch and a duplicate decoder. The unit-scale test and older probes
still call `e2m1_pair`. The study did not time plain or fallback matrix
kernels separately. The change to the quad kernel is for simplicity.
MXFP8, activation quantization, accumulation and the exact-mode attention
order are unchanged.
