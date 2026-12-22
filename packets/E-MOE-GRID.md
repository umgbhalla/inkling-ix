~~~text
id:         E-MOE-GRID
track:      T-MODEL
module:     Engine.swift MoE calls, moe.metal and stream.metal sum_experts
status:     built
owner:      ix-astra
depends:    E-PLAN-TILES, E-STEP-BIND
produces:   Share one dispatch per independent MoE operation across the active tokens
ladder:     L4 [S] measured. Preserve each token's reduction, quantizer rounding and expert order.
acceptance: Keep the existing scalar route, activation, and sum arithmetic. Compare prompt and verification state at short and long widths and measure encoding, GPU and wall costs.
branch:     pk/E-MOE-GRID
~~~

## Batch independent operations

The router, both activation quantizers, SwiGLU and expert sum operate on
independent tokens. Put the token on the second grid axis. Only scratch
buffers advance by the token stride. The bias, threadgroup boundaries,
per-row peaks and summation order stay the same. Single tokens and older
libraries keep the prior dispatch path. Both entry points call the same
row function.

Each visit now uses 5 dispatches [S] for these operations instead of
5 per token [S]. Over 48 visits at width 32 [S] that removes 7,440
dispatches [S]. This count excludes the expert matrix products and
planning, which were already batched.

## Paired measurements

Compare the libraries with the same host and the head table. The baseline
is da8e442 [S]. Values are median changes at matching positions, candidate
minus baseline. Negative is faster. The second run reverses the library
order. See `probes/results/clean/ixperf-pcheck-mg-*`.

| Mode | Tokens [S] | Pairs per order [M] | GPU ms, original first [M] | GPU ms, changed first [M] | Wall ms, original first [M] | Wall ms, changed first [M] |
|---|---:|---:|---:|---:|---:|---:|
| Verification | 8 | 6 | -0.066 | -0.098 | -1.227 | +0.122 |
| Verification | 16 | 8 | -0.780 | -0.769 | -1.967 | -2.328 |
| Verification | 29 | 3 | -0.981 | -1.284 | -1.845 | +2.513 |
| Prompt | 32 | 12 | -1.348 | -1.416 | -3.067 | -2.381 |

At prompt width 32 [S] CPU encoding fell by 2.623 and 0.904 ms [M].
Long alternating runs were mixed. At width 256 [S] the median paired
wall change was +268.006 ms over just 3 timed pairs [M].

Separate CLI builds include the prompt's final pick and pipeline the
chunks. At width 64 [S] on 480 code tokens [M], the original-first
run took 2.22 versus 1.85 seconds [M]. With order reversed, baseline
took 1.68 and changed took 1.61 seconds [M]. The first pick matched.
At width 256 [S] on 1,208 chat tokens [M] the original-first pair took
4.46 versus 4.32 seconds [M]. A clean reverse-order repeat measured
3.32 seconds for the baseline and 3.25 seconds for the change [M].
Clocks varied. See `ixperf-pf-mg-*`.
These samples do not establish a general decode speedup.

## Checks

Paired state matched after each step, including the local cache wrap and
the last partial chunk. The standalone builds matched 244,589,572 saved
bytes [M]. The copy run on chat and the neural runs on code and the short
reference matched 384 plain IDs [M]. The rounding check matched all
8,890 midpoint and neighbour inputs [M]. The delayed input test and the
dense and expert word comparisons also passed.
