# PERF2-IXLEAN-KERNELS — design + benchmark plan for two GPU kernels

Status: design/feasibility research only. **No GPU execution, no existing files edited.**
Machine facts quoted from repo: Mac16,6 M4 Max 40-core / 64 GB (spec/18 L5); DRAM read roof
475–523 GB/s [M ROOFLINE-BASELINE.md L5]; small-workload SLC knee ~40–64 MB [M GAP-GPU-02,
spec/13 L345]; Metal 4 / Xcode 26.6. Tags: [M] measured, [S] source/spec, [E] estimate,
[unverified].

---

## 1. Lossless bf16 block code: layout, bytes, GEMV benchmark

### 1.1 What is specified now (and what is not)

- Fixed math codec: `lean/spec/IxSpec/BlockCode.lean` L6–L9: per block one exponent `top` and
  width `w`; each weight code is `(top - exponent)` in `w` bits plus **8 raw sign+mantissa
  bits** (sign bit 7, mantissa bits 6..0; bf16 raw bits 15..0 = sign, exp[7:0], mant[6:0]
  per L13–L15). `encode = offset*256 + sign*128 + mant` (L17); `decode` L19–L20.
  `decode_encode` L23–L26 proves exact 16-bit word for all `x<65536` including NaN and -0,
  assuming `expo x ≤ top`; `encode_lt` L29–L36 proves each code < 2^(w+8).
- **Not specified anywhere frozen:** block size 64 (only in the Python probe,
  `probes/weights/bf16_entropy.py` L22–L23, not in BlockCode.lean); exact header packing
  (`top` 8 bits + `w` field width); script uses `8+4=12` header bits (L23) while its comment
  says “3-bit width” (L22) — a real inconsistency; block traversal order/per-row vs global;
  packing of the `w+8`-bit codes; byte alignment; offset table for variable-width blocks;
  partial final blocks (`x[:x.size//64*64]` silently drops them, L23); raw/escape fallback if
  `w=8` expands; NaN/Inf policy (decode is payload-preserving, so no canonicalisation allowed).

### 1.2 Proposed concrete bit-exact storage layout (matches BlockCode.lean)

Block = 64 consecutive weights along K, row-major: row `r` has `nb = ceil(K/64)` blocks
(K=2304 → 36; K=3072 → 48; K=1152 → 18; K=576 → 9). All model tensors are K%64=0
[header, §1.3].

**Canonical codec per block (fixed):**
```
top = max_i exponent(w_i)                    # 0..255, 8-bit
w   = bit_width(top - min_i exponent(w_i))   # integer: bit_width(0)=0, else floor(log2(r))+1
                                                # 0..8; fits 4 bits
for i in 0..63:
    off_i = top - exponent(w_i)              # <= 2^w - 1; requires exponent <= top
    sm_i  = (sign(w_i) << 7) | mantissa(w_i) # raw 8 bits, preserves -0/subnormal/NaN payload
```
Decode: `exponent = top - off_i; word = (sign<<15)|(exponent<<7)|mantissa`; exact for every
bf16 bit pattern. `w=0` means all 64 exponents equal `top` (works for all-zero / all-subnormal
/ all-exp255 blocks; NaN payload and sign preserved). `w=8` with span 0..255 is valid but
costs 130 B vs 128 B raw; for safety allow `w` code 8 (no special case), or a tensor-level raw
mode if a tensor’s encoded size ≥ raw. **No NaN canonicalisation, no flush of subnormals, no
reordering of weights.**

**Byte layout proposal (GPU-friendly, 16-bit block header, 16-byte row alignment):**
- Header per block: 2 bytes little-endian: bits 0..7 `top`; bits 8..11 `w` (0..8); bits
  12..15 flags (0=normal codec, 1=raw-fallback 64 bf16 if ever needed; other codes reject).
  A 16-bit header adds 4 bits/block vs the probe’s 12-bit header (+0.0625 bits/weight).
- Payload per block is split into two byte-aligned planes:
  - 64 bytes `sm` plane: one byte per weight `i=0..63`, bit7=sign, bits6..0=mantissa.
  - `8*w` bytes exponent plane: either (a) `w` bitplanes, each one little-endian `uint64`
    where bit `i` is bit `b` of `off_i` (b=0..w-1); or (b) packed `w`-bit codes LSB-first
    (`BlockCode.encode` serialisation). Bitplanes are recommended for Metal: `off_i =
    sum_b (((plane[b] >> i) & 1) << b)`, no unaligned cross-word bit extraction; each plane
    is a natural 64-bit load. Plane (b) is numerically identical but needs shifting across
    word boundaries.
  - Per-block payload size = `64 + 8*w` bytes (always a multiple of 8; no bit padding).
    Total block bytes = `66 + 8*w` (header included).
- Per-row layout: fixed header table of `nb` 16-bit headers (padded to 8 or 16 B), then the
  `nb` payloads in block order. All payload offsets are computable from the row’s header
  table by a prefix sum of `8*(w_b+8)` bytes; **no per-block offset table**.
- Per-tensor metadata: `uint32 row_start[tot_rows]` absolute byte offset (or per-row lengths
  + one prefix on load); a small tensor descriptor (rows, cols, nb, base). All compressed
  tensors <4 GiB (unembed ≈0.68 GB), so uint32 offsets suffice; append-only packed blob with
  16-byte aligned rows and 8/16-byte aligned header tables.

### 1.3 Actual bytes including headers, alignment, row table [E, from M inputs]

Header parse of `model-00001-of-00001.safetensors` (read-only, no weights scan):
145 BF16 tensors ≥1 MB, embed excluded == the WEIGHT-ENTROPY scope. Weighted by loop repeats:
raw **3.502669824 GB/token**; **27,364,608 blocks**; **723,264 row-offset entries**.
Unembed is [201024,2304] 0.9263 GB; dense is 2.576 GB; all included K are multiples of 64
(2304/3072/1024/1152/576/384/128…) so no partial blocks.

| Component | Value | Note |
|---|---:|---|
| Raw (WEIGHT-ENTROPY scope) | 3.5027 GB | 16 bits/w [M header] |
| Probe block code (12-bit hdr, no offset table) | 2.563 GB | 11.7 bits/w [M WEIGHT-ENTROPY L9] |
| 16-bit header delta (4 bits × 27.36M blocks) | +0.0137 GB | +0.0625 bits/w [E] |
| Row header table + payload byte-align inherent | included above | 2 B per block; payload 8B-multiple |
| Per-row uint32 offsets (723,264 × 4 B) | +0.0029 GB | negligible, 0.013 bits/w |
| 16B row + 8B header-table alignment | +~0.008–0.015 GB | avg ~7.5 B/row padding + header pad [E] |
| **Realistic codec total** | **~2.58–2.59 GB/token** | ~11.78–11.83 bits/w; saves ~0.91–0.92 GB vs raw |
| Per-block uint32 offset table (if used instead) | +0.1095 GB | 0.5 bits/w — avoid; row table is 38× smaller |
| Save vs raw / stack effect | 5.66→~4.74 GB/token | ~19.3% bytes; at 500 GB/s ceiling 88→~105 tok/s (spec/17 says 106 with ideal 4.72) [E] |

Notes: 2.563 GB from probe uses mean width from weights; exact per-tensor encoded size must
be measured in the next CPU probe (block-width histogram, alignment padding, final row
offsets). The probe excluded BF16 tensors <1 MB and embed; those (~0.16 GB gap to 3.66) stay
raw unless a separate pass covers them. Experts are NVFP4/MXFP8 (1.839 GB/token), **not**
bf16 and not compressed by this codec [S spec/01 L20–21, PERF-03 L25–27]; do not apply M4
to the 1.839 GB expert wall. The “MoE expert shapes” in the benchmark are geometry controls
for unpack throughput (N=2304,K=2304 and N=2304,K=1152 / N=1152,K=2304 logical expert shapes
inferred from U8[128,2304,1152] + scales [header]), not a production bf16-expert format.

### 1.4 Minimal Metal benchmark plan

No GPU run here; execute later only via `probes/harness/ixprobe` (GPU lease, short walls,
interleaved A/B, stop on error).

**Pre-kernel (CPU, seconds): encode-decode bit-exactness + real-size stats**
1. Encode/decode all 65,536 bf16 bit patterns through every width 0..8, plus crafted blocks:
   ±0, subnormal min/max, ±Inf, quiet/signaling NaN payloads, exponent span 0 and 255,
   `w=8` expansion blocks. Require 0 mismatches and BlockCode.decode_encode agreement.
2. Encode all 145 in-scope tensors in chunks (or at least unembed + 3 representative dense
   matrices) with the exact proposed layout; round-trip compare 16-bit words; record width
   histogram, per-tensor/weighted bytes, row table/alignment padding. Check padded vocab rows
   either skipped (real 200058) or encoded; keep consistent with production.

**Kernels (same accumulation order for raw and packed paths)**
- `K_raw`: y[n] = Σ_k W_bf16[n,k]·x[k], row-major raw bf16; one warp/simdgroup per row (or
  tuned threadgroup per tile of rows), vectorised 16 B loads; bf16 bits → f32 by
  `as_type<float>((uint)u16 << 16)` (explicit shift, no implicit float→bfloat casts — see
  METAL-PERF2 web pitfall), f32 FMA order fixed.
- `K_code`: same x, same row/tile mapping and **identical f32 multiply/accumulate order**;
  per block: load header; load 64 B `sm`; load `w` uint64 bitplanes; reconstruct exact bf16
  bits `(s<<15)|((top-off)<<7)|m`; convert via shift to f32; accumulate. Test both
  “one warp per row, lane = 2 weights” and “warp per row, lane = block lane” layouts; if
  rows are long, try 2–4 warps per row with fixed reduction tree. Header table scan: lanes
  load headers and prefix-sum widths with shuffles/shared; no divergent `w` within a warp
  when all lanes process the same block (uniform branch).
- Correctness gate before timing: `K_code` output must be **bit-identical** to `K_raw` on
  random x/weights and crafted accumulation-order vectors (e.g., 2048+ones), over multiple
  runs; encode/decode bits equal. If using Metal compiler flags, use the exact-mode safe
  flags (`-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise -ffp-contract=off`) and
  one fixed reduction order; record flags/hash.

**Shapes (M=1)** — dense/unembed production shapes from header unless noted:
`(N,K) = (2304,2304)`, `(3072,2304)`, `(2304,3072)`, `(1024,2304)`, `(200058,2304)` or
`(201024,2304)` unembed, and expert-like `(2304,1152)`, `(1152,2304)` (geometry only).
Include one small shape and at least one large buffer >64 MB (ideally full unembed or a
pooled N=65536×2304) because 2304×2304 raw is only 10.6 MB and fits the 40–64 MB SLC [M
GAP-GPU-02], so repeated small-shape timing measures cache bandwidth, not DRAM.

**Measurements / reporting**
- Interleaved A/B in one process (5+ repeats interleaved; report p50/min and cold/warm
  separately); record kernel time, command-buffer commit→complete, raw bytes read, encoded
  bytes read (incl. headers/row table/alignment), effective raw GB/s and coded GB/s.
  Cross-check raw baseline against 475–523 GB/s read roof [M] on a large buffer.
- Projection: weighted over the 145 tensors × loop repeats, `T_raw` = Σ mult·t_raw(shape),
  `T_code` = Σ mult·t_code(shape). Token-equivalent total = `T_code + (1.839 + 0.16) GB /
  500 GB/s` (experts + local KV untouched; or measured expert/KV baseline); report tok/s
  ceiling-equivalent = 1/total, and dense+head-only time ratio `T_code/T_raw`.
- Pre-registered gate: **keep** if bit-exact and weighted `T_code ≤ 0.85·T_raw` (≥15%
  speedup; expected roof ratio 2.58/3.50 = 0.737) on both a dense shape and unembed/large
  shape; **kill** if weighted `T_code ≥ 1.00·T_raw` (not faster end to end, spec/17 L13) or
  any large-shape regression >2%. Borderline 0.85–1.00: at most one optimization round
  (layout/occupancy), then keep only if ≥10% end-to-end and no complexity surprise. Also
  kill if decode is so ALU/latency bound that coded bandwidth <~0.75× raw achieved bandwidth.

### 1.5 Risks (M4)

- Header/width disagreement (12 vs 11 bits) and missing byte layout; freeze one contract
  after checking exact bytes; BlockCode.lean does not yet include block size 64, header
  packing, width bound `≤8`, or per-block prefix/offset semantics.
- Width-8 blocks expand (130 B vs 128 B); special/NaN/Inf blocks must not canonicalise or
  drop; partial-block and padded-vocab policy; unknown divisor of `top - min` if header
  width saturates; reject invalid `top-off` underflow.
- ALU/issue cost: per weight ~1 byte sm load + `w` bit tests/shifts + exponent reconstruct +
  bf16→f32 + FMA; with w≈3.5 this is ~8–12 extra int ops/weight over raw. 1.75B weights ×
  ~10 ops ≈ 17.5 GOps/token ≈ 1–2 ms at GPU INT/FP rate vs ~5 ms compressed read: could
  erode the 27% byte saving; only measurement decides. Bitplane extraction avoids unaligned
  shifts; uniform `w` per block avoids warp divergence; avoid redundant bitplane loads per
  lane via shared/register broadcast.
- SLC makes small-shape measurements optimistic and not representative; row starts are
  variable-length, so use aligned rows/header tables and ensure coalescing within a row;
  one warp per row shape may underutilize memory parallelism at small N.
- End-to-end byte model: codec covers only 3.503 GB of dense+unembed bf16; experts 1.839,
  KV 0.16, small tensors remain; saving ≈0.91–0.92 GB/token, not 27% of total (≈16% of
  5.66). Loading/encoding is one-time offline and needs storage/format versioning.
- Metal bf16 conversion caveat: implicit float↔bfloat casts were miscompiled in some
  kernels [S METAL-PERF2.md L70–71, L94]; use integer bit shifts and test bitwise.

---

## 2. Certified 6-bit output-head screen

### 2.1 Bound, current measurements, and scale warning

Head: unembed BF16[201024,2304], real rows 200058, row norms ~1.0 [M HEAD-SCREEN L3,
PERF-03 L21–22]. Input y is final RMSN bf16 [S refmath O1 L232]; logits are f32 [S O2 L233];
final softcap 30·tanh(logit/30) and mask ≥200058 → −∞ [S O3/O4 L234–235, spec/01 L22].
For low-bit row `q_i` and hidden `h`:
`s̃_i = h·q_i`; `e_i = ||w_i − q_i||₂`; `E_i = ||h||₂·e_i` (Cauchy–Schwarz). With
`lo = max_i (s̃_i − E_i)`, every row with `s̃_i + E_i ≥ lo` survives; discarded rows cannot
be a maximizer (Lean `NoLoss.screen_sound` + `screen_error` + `bounds_transfer`,
NoLoss.lean L33–L68; row error rounded up and screen’s own float error are still owed,
spec/18 L59). Script quantizer: block 32 along D, scale `m/L` with `L=2^(bits−1)−1`,
`q = rint(x/s)·s`; storage estimate `rows·D·(bits + 8/32)/8` [HEAD-SCREEN L6, script L12–18].

| bits | table GB (8-bit scale/32) | row err median | candidates at alignment 0.15 / 0.25 / 0.4 / 0.6 (median) |
|---:|---:|---:|---|
| 3 | 0.187 | 22.7% | all / all / 199,699 / 41 |
| 4 | 0.245 | 9.7% | 198,467 / 3,670 / 2 / 1 |
| 5 | 0.302 | 4.5% | 813 / 1 / 1 / 1 |
| 6 | 0.360 | 2.2% | 1 / 1 / 1 / 1 |

All proxy cells kept the true argmax (24 synthetic h per cell); hidden states are SYNTHETIC
unit-norm `h = c·unit(w_t) + sqrt(1−c²)·noise` — **NOT real activations** [HEAD-SCREEN L13–14].

**Important omitted factor [M weights + E]:** `model.llm.norm.weight` (O1 gamma) was read
read-only: mean 5.49, RMS 5.57, min 0.081, max 19.5, L2 norm 267.4. Since RMSN output has
RMS 1 before gamma [S refmath L20, O1 L232], real `||y||₂` is ~250–270 [E], not 1 as in the
proxy! `E_i = ||h||·e_i` therefore scales by ~267: 6-bit median `E_i ≈ 267×0.022 ≈ 5.9`
logits, comparable to the logit standard deviation (~5.6 for random rows) and far larger
than a typical top-1/top-2 margin (~0.5–1.5 [E]). Even under a rough Gaussian estimate this
gives ~10³–10⁴ surviving rows at 6-bit (not 1), plus heavy tails/uncertain tokens. Bytes are
still likely very good (e.g., 5k rows × 4,608 B = 23 MB on top of 0.36–0.38 GB vs 0.922 GB),
but the proxy candidate table must not be used as evidence; **re-run on real final hidden
states** (spec/18 L52–53 first experiment). Also row error p99/max was not reported; a row
with 10% error has `E≈27` and can keep its own upper bound wide.

### 2.2 Concrete 6-bit table format [E, arithmetic]

Recommended: block 32 along K (72 blocks per 2304-row), 6-bit codes in **bitplanes** or
packed 6-bit two’s complement (`rint` values ∈ [−31,31]), plus a scale per block. Decide
scale dtype from measured row error:
- 8-bit scale assumed by HEAD-SCREEN: row 72×(24+1)=1800 B; 200058 rows = **360.10 MB**;
  pad row stride to 16B (1808 B) → **361.7 MB** (+1.6 MB). An FP8/E4M3 scale is too coarse
  near ~0.002 block scales (subnormal/6% relative error) unless error is recomputed; a
  custom 8-bit fixed/log scale needs proof.
- fp16/bf16 scale (16 bits/block): block 26 B, row 1872 B (16B-divisible), 200058 rows =
  **374.5 MB**; error contribution ≪0.1% for fp16, row error stays near 2.2% [E].
- fp32 scale: 7 bits/weight total → **403.3 MB**; upper bound.
All are fixed-size rows → O(1) row address, no offset table, GPU-decodable. Hidden `h` is
bf16→f32; multiply-decode per lane (warp lane = one code in a 32-weight block; warp per
row or warp per subset of blocks; reduce in fixed order).

### 2.3 Floating-point / bound hazards (must be certified, not just measured)

1. **Certify the production logit, not the real dot**: C-mode logits are f32 accumulation
   of bf16 products [S refmath O2]; products are exact in f32 but summation rounds. Add
   screen-dot error `ε_screen` and production logit rounding `ε_prod`:
   `|fl(h·q) − fl_prod(h·w)| ≤ ||h||·||w−q|| + ε_screen + ε_prod`, with conservative
   Higham-type bounds `ε_screen ≤ γ_D·||h||·||q||`, `ε_prod ≤ γ_D·||h||·||w||` (D=2304,
   γ_D≈D·2^-24≈1.4e-4; tighter if fixed tree/cspec is proved). At 6-bit and ||h||=267,
   `E≈5.9` dominates `ε≈0.04–0.07`, but at 8–9 bits `ε` matters. CC/GPU fast-math, FMA
   contraction, FTZ denormals, and reduction order can change the result; fix accumulation
   order and compile safe/precise (GAP-GPU-07).
2. **Row error `e_i` must be an upper bound** of the *stored* quantizer, computed offline
   in f64/high precision and rounded up (nextafter/f32-up), or stored as f64; include actual
   scale dtype/quantizer (not script Q). Never let `e_i` round down. Recheck `h` norm
   `||h||₂` with upward rounding (or f64) — norm reduction in f32 can underestimate.
3. **Outward rounding of interval operations**: `E_i`, `s̃_i ± E_i`, `lo = max lower`,
   and division by T / softcap must round in the safe direction, or add an explicit margin
   (`lo` computed downward, `hi` upward; `nextafter` or `(1+γ)` inflation). A single
   rounded-up `lo` or rounded-down `hi` breaks the certificate silently near ties.
4. **Discard inequality/tie rule**: discard only when `hi_i < lo` strictly (keep equality);
   `lo` is a lower bound on the maximum; pivot row must survive (`hi_j ≥ lo_j` requires
   E≥0 and no underflow/NaN). If any row/scale is NaN/Inf or invariant fails, do not discard.
   `screen_sound` preserves the whole maximizer set, so any deterministic tie-break (smaller
   id) remains safe — if bounds are valid and inclusive.
5. **Quantizer reproducibility**: `np.rint` ties-to-even vs GPU `rint` vs FMA; block `max`,
   scale division, integer rounding, and `q = code*scale` must be bitwise identical between
   offline packer, screen kernel, and error computation; GPU safe mode must match CPU IEEE
   RN/RTNE; test all boundary cases. Scale dtype change alters e_i; recompute from stored Q.
6. **Softcap / temperature / Gumbel noise**: `30·tanh(x/30)` is monotone in ℝ, `x/T` is
   monotone for T>0, adding the same fixed noise g_i preserves bounds (`bounds_transfer`);
   but production uses a fused/approximate softcap whose precision is **unknown** [S
   refmath O3 L234], and fast tanh is not guaranteed monotone/accurate (up to 24 ULP
   [M METAL-PERF2 L51]). Either evaluate monotone softcap in safe/precise mode and prove
   monotonicity on the logit domain (including saturation), or bound the approximation error
   and use interval endpoints. Gumbel-max token-identity also needs the exact same PRNG→noise
   values as the reference; if the reference samples via top-k/p categorical rather than
   Gumbel, verify distribution/token equivalence separately (M2 spec/18 L16).
7. **Padded vocab / −∞ / non-finite**: only rows 0..200057 are real; masked row ids
   200058..201023 must never appear in candidate gather; if any low-bit row is NaN/corrupt,
   fallback for that token (or full head). Non-real rows must stay −∞ after softcap
   (spec/03 F-SAMP).

### 2.4 GPU screen/probe plan, fallback, expected best case and kill criteria

1. **Real-activation probe first (no kernel yet): dump final hidden states y (bf16 after
   final RMSN) and true f32 logits for a fixed corpus covering prose/code/multilingual/
   uncertain positions (spec/18 first experiment).** For each token re-run quantizers at
   3/4/5/6/8 bits with the *actual stored* format (8-bit vs fp16 scale, block32), compute
   rounded-up e_i, ||h||, bounds with margins, verify true argmax retained and count
   candidates / bytes. Report median, p90/p99/max candidates, row-error p99/max, fallback
   rate. This settles whether M1 is useful; proxy unit-norm states cannot.
2. **Screen kernel (Metal)**: kernel S computes `s̃_i = h·q_i` and `E_i` for all 200058 rows
   from the fixed-size low-bit table (warp/threadgroup per tile; bf16 h staged in
   threadgroup/SLC; 6-bit decode parallel per lane; f32 fixed accumulation order), writes
   per-row `s̃_i, E_i` or `[lo_i, hi_i]` to scratch (~0.5–1.6 MB). Reducer R computes
   `lo = max_i lo_i` (f32/downward-safe). Candidate gather G scans `hi_i ≥ lo`, compacts
   survivor ids (atomic counter; count), then full-row bf16 GEMV K_full computes exact
   logits for survivors using the same accumulation order as the production head; final
   softcap/temperature/Gumbel/top-k reduction + token. For tiny candidate counts, a
   two-kernel variant can do gather+dot in one dispatch; avoid CPU readback (sync ~70 µs
   [M GAP-GPU-05]). Measure kernel S, S+R, S+R+G, S+R+G+K_full separately, interleaved
   against baseline F = full 200058-row bf16 head GEMV (0.922 GB real rows vs 0.926 GB
   padded; also test 201024 padded if production uses it). Gate bitwise equality of final
   token/logit vs F on many synthetic + real h; test seeded Gumbel sampling and softcap.
3. **Fallback**: per token, if candidate count > C_fb or any non-finite/bounds violation or
   table hash/version mismatch, run baseline F (full head). Byte break-even for F is
   `C_be = (0.922 GB − lowbit_bytes)/4608 B`: with 0.36–0.375 GB table, **C_be ≈
   118,000–122,000 rows** [E] (padded head ~123k); so bytes stay positive for most non-catastrophic
   candidate counts, but random-row gather bandwidth/latency and kernel launches make the
   practical C_fb much lower — tune on synthetic candidate lists (e.g., 1, 100, 1k, 10k,
   50k) and set C_fb where measured screen+gather time exceeds measured full-head time
   (likely tens of thousands of rows [E]). Always test fallback path itself bitwise.
4. **Expected best case**: real y may yield median ~10³–10⁴ candidates at 6-bit due to
   ||h||≈267; table read 0.36–0.375 GB + candidate rows (5–50 MB) ≈ 0.37–0.43 GB vs
   0.922 GB full head → head read ~2.1–2.5× less; kernel time roof ~0.74–0.86 ms vs
   1.84 ms at 500 GB/s, so head phase ~2× faster if S is bandwidth-bound; total token
   5.66→~5.1 GB (or M4-stacked ~4.4 GB [E], matching spec/18 L44 only when M1 is stacked
   after the ~0.68 GB lossless-coded head: 4.72−0.68+0.36=4.40; M1 alone saves ~0.56 GB
   vs raw unembed). If 6-bit candidate counts are huge, 7–8 bits table 0.42–0.48 GB may
   trade candidates for bytes; measure both.
5. **Kill criteria (pre-register, real activations)**: kill M1 if on real activations
   median candidate count >~50k rows or mean total head bytes (`lowbit + C*4608`) ≥ full
   head bytes (C ≥ ~120k at 6-bit), or if screen+gather measured time is not ≥1.15× faster
   than full bf16 head on median tokens (or fallback rate >~30–50% of tokens). Kill if the
   certificate cannot be made sound without a loose margin that makes C ≥ C_be, or if
   softcap/Gumbel equality with the production kernel cannot be established. Keep only if
   bit-exact token match, real-activation candidate distribution acceptable, and measured
   head latency/bytes improve materially; then integrate behind exact mode with Lean
   proofs of rounded bounds.

### 2.5 Prior art (brief web survey, 2026-12-22)

- Lossless block/exponent coding: **DFloat11** (arXiv:2504.11651, NeurIPS 2025) Huffman-codes
  BF16 exponents + GPU LUT/two-phase online decode, ~30% model size reduction bit-exact [S
  abstract]; **Unweight** (Cloudflare Research, 2026) separates sign+mantissa and
  Huffman-codes exponents over per-tensor 16-value palette with verbatim escape rows, 15–22%
  lossless [S blog/paper snippets]; **NyoomFloat12** (NeurIPS 2026) fixed 12-bit BF16
  format dropping the constant top exponent nibble, 8 weights in 12 bytes, warp register
  decode [S snippets]; **Page Parcels** (arXiv:2612.21497) per-page exponent recoding [S];
  ZFP/#2508.19263 shared-exponent block + bit-plane coding [S]. M4’s simple shared-top +
  width block code is a low-cost deterministic cousin (no Huffman/LUT, 11.7 bits/w [M]) —
  no Metal version found in repo search prior art list (spec/18 L69); our concrete bitplane
  layout is still needed for Metal and Lean proof lines up.
- Certified head screening: **CSV-Decode** (arXiv:2511.21702) clusters embeddings and uses
  centroid+radius (Cauchy–Schwarz) bounds for exact top-k certification and ε-softmax, with
  sparse GEMV kernels [S abstract + GitHub]; **certhead** (PyPI) stores a low-bit copy,
  derives per-row score intervals, discards provably non-winners, refines survivors /
  falls back to dense [S snippet]; **vLLM RFC #75643** exact LM-head candidate pruning with
  up to three 1-bit residual stages + full-weight recompute of survivors [S snippet];
  **Certunda** (arXiv:2612.12468) certifies correctly rounded BF16 outputs via hardware
  accumulation error model and recomputes 2–8% uncertified, 1.6–2.2× cost on NVIDIA [S/
  unverified]; verified-head work (“The Work a Verifier Needs”, int8 head matching
  production rounding) stresses bounding the *production kernel’s* rounding, matching our
  §2.3 hazards 1–3/5 [S snippet]. So M1’s concept is established; novelty here is a
  Metal/L1-certified version on this exact checkpoint and real-hidden-state candidate
  profile (unknown).

---

## 3. Next probes (ordered, no GPU until probes 1–2 pass)

1. CPU codec conformance + actual byte accounting on all 145 BF16 tensors; verify width
   histogram, padding, row table; freeze header/plane layout (and reconcile 12 vs 16-bit
   header, block 64 in BlockCode.lean).
2. CPU real-activation head-screen rerun using dumped final hidden states (spec/18 first
   experiment): report p50/p99 candidates/error, scale dtype, bits 3/4/5/6/8, verify argmax
   kept and quantified margins incl. screen/prod float error and softcap/Gumbel.
3. If (1) codec fits and (2) real activations still leave bytes on the table: one short
   ixprobe GPU lease runs (a) raw bf16 GEMV vs block-code GEMV bitwise A/B on dense/unembed
   shapes (including >SLC buffer) and (b) 6-bit screen S/R/G/K_full vs full-head baseline,
   both interleaved, short walls, lease released, scratch deleted.
4. Fold results into spec/17, spec/18, probes/results/WEIGHT-ENTROPY.md / HEAD-SCREEN.md
   (owner ix-lean); update Lean obligations (row-error upper bound, float error bound,
   inclusive discard, monotone cap/noise) before any production kernel claim.
