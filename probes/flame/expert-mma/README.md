# Expert matrix arithmetic

This experiment compares the production expert projections with block
dots on SIMD-group matrices. Only the probe uses the new arithmetic.
Changed output bits are expected.

## Time available

The inputs are the published Cut reports in `../out/` for plain-short,
check4-long and check8-long. Sum cost_us and bytes by kernel, and divide
bytes by 510 million per millisecond [E]. Each line covers both expert
projections for the step. Sizes are logical decimal MB [E]. The signed
gap is the time remaining if arithmetic were free at the nominal
bandwidth. Dispatches overlap, and the byte ledger uses recorded routes.
A negative gap can reflect overlap or reuse. Individual positive gaps
cannot be claimed as independent savings.

| Width [S] | Expert kernel suffix | Cut ms [M] | MB [E] | Floor ms [E] | Gap ms [E] |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | nvfp4 | 3.783 | 1585 | 3.108 | +0.675 |
| 1 | mxfp8 | 0.551 | 264 | 0.517 | +0.034 |
| 4 | nvfp4_2 | 4.911 | 2873 | 5.634 | -0.723 |
| 4 | nvfp4_4 | 2.604 | 795 | 1.559 | +1.045 |
| 4 | mxfp8_2 | 0.696 | 519 | 1.018 | -0.322 |
| 4 | mxfp8_4 | 0.462 | 141 | 0.276 | +0.186 |
| 8 | nvfp4_2 | 6.521 | 4170 | 8.177 | -1.656 |
| 8 | nvfp4_4 | 6.735 | 1970 | 3.863 | +2.872 |
| 8 | mxfp8_2 | 0.866 | 890 | 1.746 | -0.880 |
| 8 | mxfp8_4 | 1.126 | 274 | 0.537 | +0.589 |

The wide indirect grids are empty. At widths 1, 4 and 8 [S] the combined
gaps are 0.709, 0.186 and 0.924 ms [E]. This suggests room to test the
NVFP4 kernels. The MXFP8 totals alone leave at most 0.034 ms [E] under
this model. The experiment includes the input conversion cost.

## Arithmetic

The [Metal language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf#page=38)
lists half, bfloat and float SIMD-group matrices of shape 8 by 8 [S].
Both paths use half inputs and float accumulators. The layout follows
the existing expert tile kernel. A group takes 8 rows [S]. Padded columns
repeat real inputs. Only active columns write back. The choice of arithmetic
is independent of the user count. Each output is rounded to BF16.

- NVFP4 uses twice each signed code. The input quantizer retains its
  scale choice, then stores the doubled code and the separate scale.
  A block has 16 products of magnitude at most 144 [S]. Their sum fits
  Int16, with magnitude at most 2304 [S]. The dot is exact if the MMA
  accumulates exact half products in FP32. Multiply by both block scales
  and divide by 4 [S]. `nva` adds these terms in ascending block order
  in FP32. `nvb` converts each scaled term to units of 2^-20 [S] and
  adds in Int64. Both apply the input row gain, then the expert gain.
- [ExactExpert.lean](../../../lean/spec/IxSpec/ExactExpert.lean) proves
  the code bound, FP32 representability of a scaled block magnitude,
  and the integer row bound. The block magnitude is at most
  139156940390400 grid units and every partial row sum has magnitude
  below 2^55 [S]. The theorem excludes the outer gains.
- MXFP8 uses 32 E4M3 pairs per block [S]. `mxa` computes the unscaled
  dot in FP32. `mxb` writes each value as an integer part plus a signed
  remainder in units of 1/512 [S]. Each of the four limb dots has
  magnitude at most 32 * 511^2 = 8355872, below 2^24 [S]. Combine in
  Int64 at the product grid of 2^-18 [S]. For finite encodings, the
  maximum magnitude is 32 * (448 * 512)^2 = 1683627180032 units [S].
  Allowing even the reserved codes decoded as magnitude 480 by the
  engine table gives 1932735283200 [S]. Both paths apply the two binary
  exponents per block and sum in ascending block order in FP32.

These are arithmetic bounds. They do not establish device behavior,
agreement with the current floating-point chains, or quality. The MXFP8
integer bound ends before converting the block dot to FP32.

## Reproduce

Run `bash probes/flame/expert-mma/build.sh` from the repository root.
The builder reads main at `2bfe90a` [S] from git and uses the local
Instruct auxiliary tables. Both arms enable the short planner, wider
attention and grouped controller projection. Only the candidate changes
the input quantizers and expert projections. It starts from the same
stock prompt as the control. Routes after the first changed visit may
differ. These are whole-step timings.

The GPU coordinator sets `MODEL` to the Instruct weights and runs [S]

```sh
for v in nva,mxa nvb,mxb; do
    for n in 1 4 8; do
        bash probes/flame/expert-mma/pair.sh "$v" "$n" || break 2
    done
done
```

Use a single tag to isolate one format. Short checks start at position
57 [S]. The probe checks pipeline counts, repeated candidate state and
restoration of control state. It reports changed IDs and hidden rows.
Timings alternate control first and candidate first. The GPU guard
projects the cost from the first steps and checks the running sum after
each command buffer.

Run `python3 -B probes/flame/expert-mma/check.py` for the CPU model.
It verifies the packed NV decoder and the scale/code round trip, the MX
limb split and recombination for constant blocks, and the row and column
coverage for each short tile. It cannot check hardware accumulation.

## Observations

All 12 FL-ema runs had other CPU activity [M]. The following observations
are diagnostic. They cannot establish clean timing or separate the cost
of NVFP4 from MXFP8. Values are the range of extra milliseconds over
both run orders and both repetitions [M].

| Candidate | Width 1 | Width 4 | Width 8 |
| --- | ---: | ---: | ---: |
| Half inputs | 4.238 to 4.251 | 6.902 to 7.172 | 12.506 to 12.572 |
| Integer grid | 7.972 to 8.006 | 20.902 to 20.955 | 38.101 to 38.239 |

The candidates were slower in all 72 pairs [M]. All sampled greedy IDs
matched. Every hidden row changed and the KV buffers differed. Candidate
replays were stable and the control recovered its original state. No
candidate advanced to a loss test.
