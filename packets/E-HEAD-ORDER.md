~~~text
id:         E-HEAD-ORDER
track:      T-MODEL
module:     engine/kernels/head_screen.metal
status:     built
owner:      ix-astra
depends:    dense_chain in 5f8c285 [S]
produces:   Match each screened or fallback logit to the new dense order and guard the overflow path
ladder:     L4 [S] measured equality to the dense engine logit. Keep the screen conservative.
acceptance: Verify a close token choice, odd and overfull candidate lists, tiny norms, and forced fallback. Compare the rebuilt engine with and without its screen.
branch:     pk/E-HEAD-ORDER
~~~

## Decision

The gather and fallback used a different fold from dense gemv. With unit input
and row A containing 1, 2^-24 and -1 at columns 0, 1 and 64 [S], the dense
order gives zero and the old head gives 2^-24 [M]. Row B scores 2^-25 [S].
The old head picked A and dense picked B [M]. Both paths now use dense_chain
and the ascending fold, including an odd last candidate. The indirect grids
still count rows. On overflow the candidate count can exceed the id buffer,
so the fallback flag must stop the gather before it reads even one id.

## Error margin

In IxSpec.SumError.Tree, use an exact real product as the leaf in each FMA.
One rounded node adds that product to the preceding accumulator. At width
2304 [S], each dense chain has 144 FMAs and the final fold has 16 adds [S].
Its depth is at most 160 [S]. The screen has at most 105 levels [S] counting
a rounded product, 72 local adds and 32 final adds [S]. Both relative factors
fit the existing gamma for 2304 products [S].

For both dots together, at most 6960 nodes [S] can contribute an absolute
flush term. With u = 2^-24 and eta = 2^-126 [S], use

~~~text
6960 * (1 + u)^160 * eta < 8.2e-35 < 2^-112 [S]
~~~

The radius includes that floor before rounding outward. The norm calculation
has at most 4864 nodes and depth 266 [S]. Above a stored squared norm of
2^-96 [S], its absolute term costs less than 5e-6 relative [S], within the
2e-4 margin [S] along with the relative rounding term. Below it we use the
full head. This argument uses the rounding hypotheses of SumError.lean.
It does not prove those hypotheses for the Metal compiler or device.

## Measurements

- On 497 saved hidden states [M] from chat, prose, code and the trace,
  all 99428826 intervals [M] contained the dense score. All 41543 gathered
  scores [M] matched the dense float bits. There were 301 odd lists [M].
- On 27 states [M] each, a NaN row error and an inflated radius retaining
  all 200058 rows [M] both forced fallback every time. All 5401566 scores
  per case [M] matched dense. With a capacity of 1 [S], 22 states [M]
  needed fallback and the other 5 [M] used their single survivor. Another
  5 tiny or zero inputs [M] used fallback. Every pick matched dense.
- Engine generation with and without the table produced identical sequences
  of 128 ids [M] on the 26-token prompt [S]. These are correctness checks.
  Other CPU work overlapped some runs, so no speed claim is made.
- P-CHAIN-ORDER holds the regression cases. Build the engine first, then
  run the probe against the resulting library.
