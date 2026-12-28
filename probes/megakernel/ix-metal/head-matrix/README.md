# Matrix-form 5-bit head screen for 4/8-token checks

Probe-only lab implementation. No engine edit. Uses the existing certified
`engine/build-instruct/head_table` (rows 200058, D 2304, 72 blocks/row, 20 B + 2 B
scale per block; `codes.bin`, `scales.bin`, `rowerr.bin`).

## Kernel and pipeline

`head_matrix.metal` adds `head_screen_matrix`, one dispatch with 1563 groups of
512 threads (16 SIMD groups/group, 8 vocabulary rows per SIMD group = 128 rows
per group). Each SIMD group decodes its 8 rows x 32-weight block into a shared
`tile[16][32][8]` float slice (lanes: 4 lanes per row, 8 codes each), then runs
four `simdgroup_float8x8` products per block:
`A = y[8 tokens x 8 K]` loaded with `simdgroup_load`, `B = q^T[8 K x 8 rows]`
loaded from the decoded shared tile, `C += A*B`. After 72 blocks `mine(C)` holds
two adjacent vocabulary-row scores per lane for one token; the kernel writes
`low`/`high` intervals with the engine's outward `head_interval` rule. All four/eight
tokens read the table once.

Candidate head stages for T=4 or 8 tokens:

1. `head_hnorm` for all tokens (same stage, separate hnorm/ctrl per token)
2. `head_screen_matrix` (one dispatch for all tokens)
3. `head_reduce_max` for all tokens side by side (separate low/partial/ctrl/fargs)
4. `head_compact` for all tokens side by side (separate high/ids/ctrl/low/fargs)
5. `head_gather` + `head_full_fallback` for all tokens side by side (separate
   ids/cand/ctrl/logits/fargs buffers; fallback indirect grid is zero normally)
6. `head_pick` for all tokens side by side (separate token/generated per token)

Stages 3 through 6 are the four batched stages replacing the current per-token
reduce/compact/gather/fallback/pick (40 stages for 8 tokens). The exact surviving
rows are still scored by the stock `head_gather` kernel; final tokens are compared
to the full BF16 `gemm_step` unembed + tail gemv + argmax baseline.

## Soundness of low/high with float matrix products

The existing table row error is

`rowerr_i = up(||w_i - q_i||_2 + gamma_D (||w_i||_2 + ||q_i||_2))`,
`gamma_D = D u / (1 - D u)`, `D = 2304`, `u = 2^-24`.

This probe decodes the 5-bit codes to **float** and uses float `simdgroup_float8x8`
multiply-accumulate into an f32 accumulator (not `simdgroup_bfloat8x8`). The bound
continues to hold with this form and float input, for the real BF16-exact y:

- Each decoded `q_i,k = code * scale` is exact in f32: `|code| <= 15` (at most 4
  significand bits) times an fp16 scale (11 significand bits) is at most 15 bits.
- Real engine hidden states `y` are BF16-exact f32 values (8 significand bits);
  therefore every `q_i,k * y_k` product has at most 23 significand bits and is
  exact in f32 (normal range; products below the f32 normal range contribute at
  most `eta = 2^-126` each, covered below). The same is true for the full
  BF16 `w * y` dot products. Thus no product rounding needs an extra radius term;
  `fma` vs multiply-add cannot add one either.
- Any f32 addition/MMA accumulation order over the D products is a reduction tree
  of depth <= D with at most D additions. `SumError.error_bound` (`SumError.lean`)
  bounds its error by `((1+u)^depth - 1) * sum|p| + ...`. For D=2304,
  u=2^-24, `(1+u)^D - 1 = 0.0001373385... < gamma_D = 0.0001373479...`, and
  `sum|p| <= ||q||_2 ||y||_2` by Cauchy-Schwarz. Hence screen rounding is at most
  `gamma_D ||q|| ||y||`; the full-dot rounding is at most `gamma_D ||w|| ||y||`.
  Both are already in `rowerr_i * ||y||`.
- The engine's `head_interval` adds the absolute flush margin `2^-112` before the
  outward `nextafter`; `D * 2^-126` is ~`2^-114.8`, well inside that margin.
  `head_hnorm` is the existing certified outward `||y||` bound (2e-4 relative
  margin > D*u, then one f32 ulp); non-finite y/hnorm or non-finite bounds force
  the full-head fallback.
- If a future variant rounds decoded q to BF16 (`simdgroup_bfloat8x8`), the
  extra `||q - bf(q)||` term is not in `rowerr` and would need a larger radius;
  this probe avoids that by using float matrix inputs. The probe's generated
  synthetic y is also rounded to BF16 before use, matching real engine y.

The probe checks that candidate final tokens equal the baseline full-head tokens
for every token; mismatch exits nonzero.

## Lab timing

Inputs: real head table, deterministic synthetic 8-token y with real-scale norms
~175-178 and BF16-exact values (weakly aligned to random unembed rows so candidate
counts are realistic instead of all-row fallback), or pass a recorded `h.bin`
(8 x 2304 float32). Baseline is the current full BF16 head path: `gemm_step`
unembed rows 200048 + 10-row `gemv` tail + `argmax_part` + per-token
`argmax_final`, at `stride=400896` floats (cap-263 engine scratch layout).
Candidate is the 6-stage head above (hnorm, matrix screen, then the 4 batched
reduce/compact/gather+fallback/pick stages), with separate per-token buffers.
After GPU clock warmup, each width 4 and 8 runs 24 alternating-order pairs and
reports median today/new ms, AB_saved/BA_saved, faster count, token equality,
candidate counts and fallback count. Kill threshold checked at both widths:
candidate must save at least 0.30 ms per check in both order medians. Total GPU
use is about 0.25-0.4 s (`[E]`, and well under 2 s).

## Build and run

    bash probes/megakernel/ix-metal/head-matrix/build.sh

Run only through the GPU coordinator / ixprobe lease:

    probes/megakernel/ix-metal/head-matrix/build/head_matrix_probe \
      engine/build-instruct/head_table \
      ~/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors \
      - 24

Replace `-` with a recorded `h.bin` (8 x 2304 float32) if desired.

SHA-256 at build:
- `build/head_matrix_probe` `238210c686a016ec3a188ed4cfe903fdd406122ef4fa801933dcefcddf43e64d`
- `build/head_matrix.metallib` `70ba937b4ada51325efd8f5cd402e5fdb759edaf3ea046bb31018cf83ac676cc`
- `head_matrix.metal` `625b4fd5b341a8f2b3e09fa51c0ea3cad726a397479fe8fca716f43205473a83`
- `main.swift` `b75ab49b35aa09beb55e63c9d2cf8073051c81d0a3f59c68750ff69255701012`
