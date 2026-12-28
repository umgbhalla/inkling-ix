# Early expert prediction

The CPU analysis uses generated tokens, with one text for each of
24 categories [S]. The input is the 128-token output line of each
`FL-gen-*` receipt [S]. Replay starts at position zero in each text.
The generation prompt is absent. The measurements describe these text
prefixes under replay, not routes from the generating process.

## Capture

The stock `ix trace` format omits the residual slot. This observer uses the
same `Engine.onVisit` hook after each visit's command buffer completes. It
reads the selected IDs, the slot returned by the visit, and the normalized
router input. These are the only tensors retained. Each text is one causal
chunk with no head. The last two fields must be exactly representable as
BF16. The observer checks this before storing them and counts GPU seconds
only for the burst guard. There are no timed variants or engine edits.

Build from the repository root [S].

```sh
bash probes/flame/prefetch/build.sh
```

The coordinator runs the capture, with `OUT` a fresh scratch directory
outside git and `MODEL` the Instruct safetensors file [S].

```sh
bash probes/flame/prefetch/trace.sh "$OUT" "$MODEL"
```

The driver checks the input text against each saved ID file before
resuming. Each text has its own ixprobe invocation. The raw files use
visit-major, token-minor order with 8 unsigned ID words, then 2304
BF16 residuals and 2304 BF16 router inputs [S]. The CPU report command
writes summary.csv and visits.csv alongside them [S].

```sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskpolicy -b nice -n 19 uv run --offline --no-project --with numpy python -B probes/flame/prefetch/analyze.py "$OUT" "$MODEL"
```

## Definitions

- A uses the preceding token at exactly the same visit. It omits the
  first token in each text.
- B uses the most recent pass over the same physical layer of the
  current token. It exists only in the second and third core passes.
  The report also includes the first pass predicting the third.
- C takes the set union of A and B where both exist. It removes
  duplicates and charges for every predicted expert.
- D takes the preceding visit's updated residual and applies the
  target layer's MLP RMS normalization and gate. It omits visit zero.
  It has no current attention output or controller information.
  The entering-partial variant instead uses the prelude output at
  the restart of each later core pass.
- The replay control alone uses the actual current router input.
  CPU FP32 matrix multiplication and exp can round differently from
  Metal. Compare replay against captured IDs to quantify the effect.
  Ranking uses sigmoid plus bias with lower expert IDs winning ties.

Hit rate is hits divided by actual experts, waste is unused predictions
divided by all predictions. The report includes unused experts per visit.
Totals pool counts over eligible visits. The registered threshold to
try a touch probe is 60% hit rate [S]. The replay control is ineligible.

## Cache budget

The Instruct header gives the following logical bytes for 8 experts
including code, scale, and the NVFP4 scalar factors [S]. MB is decimal.

| Format | First projection [S] | Down projection [S] | Total [S] |
| --- | ---: | ---: | ---: |
| NVFP4 | 23887908 | 11943972 | 35831880 |
| MXFP8 | 43794432 | 21897216 | 65691648 |

The working-set test in `probes/results/CLEAN.md` reads 843 to 852 GB/s
at 32 to 40 MB [M], then 794 at 48 MB and 698 at 64 MB [M]. This is
a bandwidth curve. It cannot establish individual cache-line residency.

The plain-step byte ledger at position 57 [S] estimates another
12.04 to 13.39 MB [E] of weights from output projection through routing.
Counting the overlapping gate makes that 23.22 to 24.60 MB [E], before
KV and activation traffic. Even a perfect NVFP4 prediction puts the full
payload plus intervening reads above the fast range. The first NVFP4
projection alone plus post-attention weights is about 36 to 37 MB [E].
Partial eviction is likely, especially for MXFP8 and larger unions.
Touching a small fraction of the first projection would reduce both
eviction pressure and the cost of misses.

## Capture results

All 1179648 routed expert IDs [M] matched the CPU replay as sets.
The following table reports hit rate and waste in percent [M]. A dash
means the predictor has no source at that visit. Previous-pass results
use the immediately preceding pass.

| Predictor | Prelude | Pass 1 | Pass 2 | Pass 3 | Coda | Overall |
| --- | --- | --- | --- | --- | --- | --- |
| Previous token | 27.67 / 72.33 | 50.44 / 49.56 | 44.94 / 55.06 | 44.46 / 55.54 | 45.08 / 54.92 | 44.06 / 55.94 |
| Previous pass | - | - | 64.46 / 35.54 | 58.52 / 41.48 | - | 61.49 / 38.51 |
| Union | - | - | 75.33 / 51.79 | 70.31 / 55.56 | - | 72.82 / 53.68 |
| Previous residual | 74.90 / 25.10 | 75.31 / 24.69 | 65.60 / 34.40 | 68.92 / 31.08 | 70.94 / 29.06 | 70.60 / 29.40 |

The union guessed 12.58 experts and wasted 6.75 per eligible visit [M].
The previous residual guessed 8 and wasted 2.35 [M]. Using the entering
partial instead at the core restart gives 69.61% hits and 30.39% waste
[M]. Using the first pass to predict the third gives 49.91% hits [M].
The captures have no timing role.

## Paired probe

Build with `bash probes/flame/prefetch/build-touch.sh` at the repository
root. The probe uses the Cut host at `debe7f0` [S]. It does not alter the
production encoder or expert weights. All auxiliary data is private.

- The pass variant retains real picks from the first two passes beside
  their first expert dispatch. The following pass reads the saved picks
  for the same physical layer alongside attention. It includes the cost
  of saving the picks, without another barrier.
- The residual variant includes the extra RMS normalization, projection,
  selection and barrier. It uses the preceding visit's actual residual,
  including at the two core restarts.
- Each variant reads one word per 64-byte interval [S] at the beginning
  of each predicted W13 code table, with no scale or W2 touches. The
  checksum has no model consumers. Each variant covers 256 KiB or 1 MiB
  per predicted expert [S]. This is address coverage, not a measurement
  of cache traffic. The pass variants touch 24 visits, the residual
  variants 47 [S]. The paired test requires matching KV, history, IDs
  and final states.

The coordinator runs these checks from the repository root [S].

```sh
p=probes/flame/prefetch/build/touch
for n in 1168 26; do
  for v in pass256 pass1024 res256 res1024; do
    bash scripts/budget.sh || break 2
    probes/harness/ixprobe FL-touch-$v-$n --repeat 2 --timeout 90 --lease gpu,mem -- env CUT_ON= CUT_READ=256 IX_LIB="$PWD/$p/ix.metallib" "$p/cut" "$MODEL" "$p/ids$n" 1 pair 20 0 1 "$v" || break 2
  done
done
```

## Paired results

The FL-touch receipts use the command above. Every run preserved the
checked state. Both orders cost time in every run [M]. The table shows
the range of added milliseconds across AB and BA medians in clean runs.
A dash means neither run was clean [M].

| Predictor | KiB per expert [S] | Position [M] | Clean runs [M] | Added ms [M] |
| --- | ---: | ---: | ---: | ---: |
| Pass | 256 | 25 | 2 | 0.106 to 0.124 |
| Pass | 256 | 1167 | 0 | - |
| Pass | 1024 | 25 | 0 | - |
| Pass | 1024 | 1167 | 0 | - |
| Residual | 256 | 25 | 0 | - |
| Residual | 256 | 1167 | 1 | 0.540 to 0.544 |
| Residual | 1024 | 25 | 0 | - |
| Residual | 1024 | 1167 | 2 | 0.989 to 1.009 |

Other CPU activity affected 11 of 16 runs [M]. Exclude them from timing
claims. Of the 100 clean comparisons, only one favored prefetch [M].
The routing hit rates above did not yield a faster step with these
address ranges and dispatch schedules. Leave the production path unchanged.
