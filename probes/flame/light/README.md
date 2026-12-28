# Light-stage costs in a fixed visit

The benchmark replays an Instruct visit in a concurrent compute encoder.
The original engine metallib executes all stock kernels. The only custom
kernels are controls or candidates. The build instruments a disposable copy
of the Swift host. It leaves the checkout's engine sources untouched.

## Method

- The first prompt token runs from embedding through the prefix preceding
  the selected visit at position 0 [S]. The replay writes the next residual
  to an unused slot to preserve the input. It rewrites the same current KV
  and history rows, so no repetition advances the context. This keeps routes
  and all live inputs fixed. Repeated weights can see more cache reuse than
  a whole step.
- Visits 8 and 20 use layer 8 in the first and second core passes. Visit 44
  uses layer 20 in the coda [S]. The residual stage is the MLP input after
  the output projection. The quantizer processes the down input, 8 rows
  of 1152 floats [S]. It does not include the separate gate-side quantizer.
- Each timed command has one encoder and no counter samples. Each pair is
  pre-encoded, runs in alternating order, and uses command-buffer GPU times
  divided by repetitions. Visit pairs contain 12 visits per arm [S]. Short
  chains repeat 32, 96 or 128 times [S]. Verify all scratch, KV and history
  bytes against the baseline after each correctness case and round. Before
  testing rewritten output kernels, poison their outputs to catch missing
  stores. There is no feedback from the sink used by context controls.
- Predeclared rule [S, Trochia messages 1457 and 1463] requires equal output
  bytes and positive savings in both order medians on both clean runs before
  considering a fix. Whole-engine speed still requires its own paired test.
  Budget is 1 s GPU per invocation [S]. The harness did not record GPU
  frequency. A clean run does not imply a fixed clock.

## Stage costs

Each cell gives run one / run two in us [M]. Omission is the paired median
of baseline minus the same visit without the selected stage and its following
barrier. Omission retains the previously computed exact output in scratch.
Alone is the first arm of a repeated identical-stage control. The last two
columns are paired microbenchmark deltas. Positive means the first condition
took longer.

| Visit | Stage | Omission | Alone | Fresh minus old | Heavy minus light |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | quant_nvfp4 | 6.73 / 10.80 | 3.00 / 4.33 | -0.10 / 0.01 | 0.76 / 0.42 |
| 8 | attn_res_norm | 6.51 / 8.09 | 5.40 / 7.99 | -0.04 / -0.38 | -0.33 / -0.07 |
| 20 | quant_nvfp4 | 7.39 / 4.10 | 2.93 / 3.06 | -0.08 / -0.08 | -0.09 / -0.98 |
| 20 | attn_res | 7.36 / 13.98 | 5.14 / 5.31 | 0.03 / -0.10 | 0.36 / -0.31 |
| 44 | quant_mxfp8 | 10.93 / 12.33 | 13.52 / 14.47 | 0.25 / 0.07 | -0.51 / 3.56 |
| 44 | attn_res_norm | 8.16 / 10.58 | 8.95 / 9.22 | 0.01 / -0.13 | -2.06 / 1.09 |

**Input age.** Both arms execute the same producer. One consumer reads its
output, the other reads a frozen byte copy. SwiGLU writes the quantizer input.
The residual microbenchmark uses a parallel copy of the saved attention
vector. Full visits use the actual projection. Placement on specific GPU
cores is outside host control. Microbenchmarks show at most 0.38 us absolute
median difference [M]. The full-visit deltas are noisy and do not establish
a repeatable gain from old inputs.

**Predecessor.** Both arms run a rotating packed query projection, a route,
an RMS norm and another route. The test reads frozen values and goes after
either the projection or the norm, immediately before a route. Every
heavy-versus-light pair of order medians changes sign [M]. The experiment
does not assign a repeatable cost to the heavy predecessor.

**Barriers.** Replacing every buffer-scope barrier with a list of scratch,
keys, values and history saved 1.69 / -1.96 us at visit 8, 0.93 / 11.42 us
at visit 20 and 2.62 / 0.06 us at visit 44 [M]. The second visit 20 run
had a 15.64 us median absolute deviation [M]. Narrowing only the barrier
between SwiGLU and quantization to scratch produced isolated tail deltas
between -0.59 and 0.10 us [M]. There is no reliable general saving.
Merging those two dispatches while retaining both outputs increased visit
time by 24.18 to 37.52 us [M]. Each worker now computes many transcendental
operations in series. This rejects that fusion layout.

## Geometry

Savings against one group for the same output, in us [M]. Each number is
the median of the clean run medians. The first row holds total threads
fixed. The second holds group size fixed and varies the number of workers.
The last uses the original MX kernel and exactly 288 blocks [S].

| Kernel and constraint [S] | 2 groups | 4 groups | 8 groups | 16 groups |
| --- | ---: | ---: | ---: | ---: |
| SwiGLU, 512 total threads | 0.68 | 0.92 | 0.85 | 1.03 |
| SwiGLU, 256 threads/group | 10.08 | 15.12 | 16.75 | 18.90 |
| MX, 288 total threads | 1.62 | 3.75 | 3.21 | 4.96 |

The largest SwiGLU difference comes from reducing serial work per thread.
The shipping SwiGLU already runs 36 groups of 256 threads [S], so those
savings cannot be multiplied into a production estimate. The stock MX
kernel uses one full group of 256 plus 32 threads [S]. It needs a direct
comparison before assigning a gain.

## Same-command schedule control

The `cause` comparison keeps the same work and barriers. It moves every
instance of one selected stage to a burst after the repeated visits, using
the exact preseeded output in the meantime. These deltas capture the cost
of interleaving and depending on the output. This ordering cannot serve
new inputs in production. It cannot identify a specific hardware stall.

| Visit [S] | In-place minus grouped quant, us [M] | In-place minus grouped residual, us [M] |
| ---: | ---: | ---: |
| 8 | 6.01 / 4.47 | 2.98 / 2.81 |
| 20 | 3.47 / 10.40 | 4.46 / 6.06 |
| 44 | 0.63 / 0.23 | 4.91 / 2.74 |

Only visit 8 had positive medians in both orders for each contrast on
both clean runs [M]. The cost of waiting for a small dispatch on the
critical path explains a repeatable part of that visit's gap. These
measurements do not give an additive breakdown across different visits.
They do not support a universal multiplier on isolated times.

## Keep the MXFP8 block mapping for engine tests

The most useful change is `light_mx_simd` in `light.metal`. The original
worker scans 32 elements for the maximum, then rounds 32 outputs [S].
A SIMD group now shares the maximum over the same finite magnitudes,
and each lane owns one input and one output. The exponent, clamping,
rounding and scaling expressions are unchanged. Use 72 groups of 128
threads for the down activation [S]. Leave other stages unchanged.

| Clean visit 44 receipt [M] | Tail AB / BA saved, us | Whole visit AB / BA saved, us | Paired visit median, us |
| --- | ---: | ---: | ---: |
| FL-light-44-cause run 2 | 6.80 / 6.37 | 7.50 / 7.31 | 7.40 |
| FL-light-44-cause-confirm run 1 | 6.68 / 6.24 | 7.97 / 8.30 | 8.14 |

The earlier run 1 had competing CPU load and is excluded [M]. The
simpler launch-only change to 16 groups of 18 threads [S] failed the
whole-visit reverse order on both clean runs [M]. All compared outputs
were byte-equal [M]. Applying the measured SIMD benefit to the 4 MX
visits [S] suggests about 0.031 ms per plain token [E]. This estimate
covers the down activation only. A full engine run is still needed.

## Reproduction

Run `bash probes/flame/light/build.sh` at the root. The GPU coordinator
used the following commands [S].

```sh
for v in 8 20 44; do
  for s in real lab cause; do
    probes/harness/ixprobe FL-light-$v-$s --repeat 2 --timeout 90 --lease gpu,mem -- \
      probes/flame/light/build/light "$v" "$s"
  done
done
probes/harness/ixprobe FL-light-44-cause-confirm --repeat 1 --timeout 90 --lease gpu,mem -- \
  probes/flame/light/build/light 44 cause
python3 probes/flame/light/report.py
```

Receipts live under `probes/results/clean/FL-light-*`. The report reads
each metadata flag, checks completion and GPU time, and recomputes order
medians from individual paired command times. It excludes dirty runs unless
requested explicitly with `--include-dirty`.
