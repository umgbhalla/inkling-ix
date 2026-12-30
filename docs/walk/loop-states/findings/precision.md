# precision (H6): massive dims and precision of the drafter features

Lens H6 of findings/pilot.md. Scripts here: precision.py (quantise taps, RedHat fc error, massive dims, K sweep),
precision_tables.py (tables), precision_h.py (the fc output itself). Raw numbers: precision.json, precision_tables.txt.
CPU only, numpy, no GPU, no new model runs.

## Method
- Traces [M]: Instruct, 7 texts: test16 (16 tok, no BOS), t6_test16bos (16), t1_prose64 (62), t2_code64 (64), t3_chat64 (64),
  t4_num64 (64), t5_rep64 (39). Token 0 is left out of every statistic and of every calibration (sink / BOS).
- Taps: x0 = 00.partial_in; incoai t04/t22/t40 = partial_out of visits 4/22/40; RedHat x0, t40, t41, t46, y
  (aux ids [0,41,42,47,48], engine mapping, pilot caveat 2 still applies).
- The traces hold bf16-rounded values already, so bf16 storage is exactly lossless against this ref (error 0 [M]).
  The engine keeps features in f32; bf16 there costs about the bf16 floor below.
- Quantisers (fake-quant, then compare):
  fp8_tensor / int8_tensor: one scale per tap per text, amax over tokens >= 1 (optimistic: calibrated on the same text);
  fp8_row / int8_row: one scale per token; int8_chan: static per-dim scale = max |x| per dim over the OTHER texts (clips);
  int8_row_ok: K=8 outlier dims kept in bf16, the rest int8 per-row; outlier ids from the OTHER texts (leave-one-text-out);
  mu_int8_row: shared bf16 mean from the other texts + int8 per-row residual; int4g32_row_ok: int4, group 32, K=8 bf16 outliers.
- Error = |q - x| over the token-specific part: sqrt(sum |q-x|^2 / sum |x - mean_t x|^2) (rel_centred). The mean over tokens is
  49-77% of tap energy [M], so error against the full vector would look 1.4-2x smaller.
- fc: RedHat fc.weight [2304, 11520] split into its 5 column blocks. Per part: error of W_p x; whole input: all 5 parts quantised,
  -> fc -> rmsnorm(hidden_norm) = hn, the vector the drafter's k/v are made from. incoai weights are absent on this machine
  (/Users/umang/models has RedHat only), so t04/t22 get feature error only.
- Reference noise: bf16 rounding of hn itself = 0.0019-0.0023 rel centred [M] (drafter k/v are stored bf16 [S Drafter.swift]).

## Numbers (median over the 7 texts [min,max]; "/" = error after that part's fc block) [M]

| tap | fp8_tensor | fp8_row | int8_tensor | int8_row | int8_chan | int8_row_ok K=8 | mu_int8_row | int4g32_ok |
|---|---|---|---|---|---|---|---|---|
| x0 | 0.031 / 0.020 | 0.028 / 0.019 | 0.098 / 0.046 | 0.067 / 0.031 | 0.032 [0.008,0.035] | 0.018 / 0.008 | 0.035 | 0.128 |
| t04 | 0.047 | 0.038 | 0.141 [0.126,0.165] | 0.106 | 0.034 [0.014,0.073] | 0.018 | 0.022 | 0.134 |
| t22 | 0.054 | 0.043 | **0.172 [0.165,0.187]** | 0.135 | 0.029 [0.022,**0.279**] | **0.022** | 0.024 | 0.144 |
| t40 | 0.039 / 0.035 | 0.037 / 0.034 | 0.074 / 0.069 | 0.053 / 0.051 | 0.034 | 0.019 / 0.019 | 0.023 | 0.138 |
| t41 | 0.037 / 0.038 | 0.036 / 0.037 | 0.070 / 0.079 | 0.042 / 0.046 | 0.018 [0.014,0.098] | 0.021 / 0.023 | 0.029 | 0.142 |
| t46 | 0.048 / 0.043 | 0.045 / 0.041 | 0.097 [0.075,0.190] | 0.066 / 0.060 | 0.029 [0.020,0.292] | 0.041 / 0.037 | 0.032 | 0.182 |
| y | 0.038 / 0.040 | 0.036 / 0.040 | 0.054 / 0.062 | 0.036 / 0.041 | 0.027 | 0.015 / 0.017 | 0.028 | 0.137 |

Whole RedHat input -> fc -> hidden_norm, rel centred error of hn per text [M]:

| text | fp8_tensor | fp8_row | int8_tensor | int8_row | int8_chan | int8_row_ok | mu_int8_row | int4g32_ok |
|---|---|---|---|---|---|---|---|---|
| test16 | 0.036 | 0.035 | 0.058 | 0.041 | 0.022 | 0.019 | 0.023 | 0.141 |
| t6_test16bos | 0.035 | 0.034 | 0.063 | 0.044 | 0.015 | 0.019 | 0.025 | 0.141 |
| t1_prose64 | 0.033 | 0.032 | 0.062 | 0.040 | 0.042 | 0.017 | 0.027 | 0.129 |
| t2_code64 | 0.031 | 0.030 | 0.063 | 0.042 | 0.046 | 0.017 | 0.030 | 0.123 |
| t3_chat64 | 0.032 | 0.031 | 0.080 | 0.041 | **0.095** | 0.018 | 0.031 | 0.129 |
| t4_num64 | 0.033 | 0.032 | 0.082 | 0.050 | 0.034 | 0.023 | 0.036 | 0.138 |
| t5_rep64 | 0.033 | 0.033 | 0.068 | 0.045 | 0.021 | 0.019 | 0.026 | 0.133 |

Worst single-token cos(hn_q, hn) over all texts [M]: fp8 0.9994, int8_tensor 0.9938, int8_row 0.9980, int8_row_ok 0.9993,
int4g32_ok 0.9899, int8_chan **0.9559** (static per-dim scales clip on chat-template tokens).

Outlier count sweep, int8 per-row with K bf16 dims (ids from other texts), rel centred, median [M]:

| tap | K=0 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| x0 | 0.067 | 0.029 | 0.020 | 0.018 | 0.015 | 0.014 | 0.011 |
| t04 | 0.106 | 0.051 | 0.031 | 0.018 | 0.015 | 0.013 | 0.011 |
| t22 | 0.135 | 0.070 | 0.034 | 0.022 | 0.016 | 0.012 | 0.011 |
| t40 | 0.053 | 0.032 | 0.025 | 0.019 | 0.012 | 0.011 | 0.011 |
| t41 | 0.042 | 0.031 | 0.026 | 0.021 | 0.013 | 0.012 | 0.011 |
| t46 | 0.066 | 0.063 | 0.054 | 0.041 | 0.019 | 0.013 | 0.011 |
| y | 0.036 | 0.028 | 0.018 | 0.015 | 0.013 | 0.012 | 0.011 |

Floor of int8 itself ~0.011 [M]: K=16 gets every tap within 1.8x of it.

## Massive dims (top-8 by mean |x|, tokens >= 1) [M]

| tap | dims in top-8 of all 7 texts | top-1 per text | top-1 mean abs / rms | energy top1 / top8 | centred energy in top8 | sign constant | pairwise Jaccard |
|---|---|---|---|---|---|---|---|
| x0 | 378, 420, 845, 1573 | 378 (6/7), 1573 | 16.8 | 0.20 / 0.35 | 0.147 | 0.90 | 0.61 |
| t04 | 378, 924, 1469, 1943, 2027, 2117, 2230 | 1943 (7/7) | 26.1 | 0.30 / 0.55 | 0.064 | 0.99 | 0.94 |
| t22 | 378, 1943, 2027, 2110, 2117, 2230 | 2027 (7/7) | 28.2 | 0.35 / 0.66 | 0.075 | 1.00 | 0.79 |
| t40 | 378, 924, 1943, 2027, 2230 | 2027 (7/7) | 15.2 | 0.10 / 0.28 | 0.060 | 0.97 | 0.66 |
| t41 | 548, 924, 940, 1943, 2230 | 924 (5/7), 1943 | 10.7 | 0.06 / 0.17 | 0.102 | 0.91 | 0.61 |
| t46 | 378, 479, 569, 940, 2012 | 569/479/940 | 15.7 | 0.11 / 0.46 | 0.105 | 0.99 | 0.73 |
| y | 479, 940, 1219, 1896, 2230 | 2230/1219/1896 | 9.6 | 0.05 / 0.15 | 0.074 | 0.91 | 0.60 |

- One shared family: 378 is massive in all 7 taps, 2230 in 6, 1943 and 2027 in 5, 2117 and 924 in 4 [M]. It is the same family
  loop-states found in B3 (2027/2230/378 in B3^0, 924/940/1943 in B3^2). The family drifts with depth: early taps
  {1943, 2027, 2230, 378, 2117}, late taps {924, 940, 479, 548, 2012}.
- Ids are stable where it matters most: top-1 is the same dim in every text for t04 (1943) and t22/t40 (2027); Jaccard 0.94/0.79
  at t04/t22 [M]. Late taps and y rotate within a ~10-dim pool (Jaccard 0.6), so a static pool of K=16 per tap covers them.
- Massive dims are mostly a constant offset: sign constant 0.90-1.00 of tokens, and they hold 15-66% of raw energy but only
  6-15% of the token-specific energy [M]. They hurt precision only by inflating the shared scale.
- BOS/token 0: amax of the tap including token 0 is up to 1.5x the amax over the rest (t41, t46, y) [M]; per-tensor scales must
  leave token 0 out (or clip it).
- RedHat fc down-weights the shared massive dims: column norm / median at 2027 0.28, 1943 0.31, 2230 0.33, 378 0.38 for t41;
  0.56-0.67 for t40; 1219 0.33, 1896 0.37, 2230 0.42 for y [M]. x0 is the exception: its massive-dim columns are 1.4-2.3x the median.
  So the trained drafter mostly ignores the offset dims of the late taps, and their error matters least.
- After fc: the fc output h still has one big dim (1573, mean abs / rms 7-13); hn = rmsnorm(h)*hidden_norm has none
  (max 2.9-3.6) [M]. Plain int8 per-row on hn: 0.011-0.014 rel centred; on h 0.024-0.038 [M].

## Verdict on H6: REJECTED as stated (direction right, size and remedy wrong)
- "Per-tensor int8 destroys over 50% of token-specific energy on tap 22": measured 0.172 rel centred, i.e. 3.0% of the energy
  [M], worst token 0.26. It is the worst tap for per-tensor int8 (2.3x t40), but nothing is destroyed.
- "Per-row scales keep it": per-row only cuts it to 0.135. The fix is carving out the outlier dims: K=8 -> 0.022, K=16 -> 0.016.
  Per-row alone fails for the same reason per-tensor does: a single massive dim (mean abs / rms 26-28 at t04/t22) sets the step
  of every row.
- fp8 e4m3 (per-tensor or per-row, same within 0.01) is 0.03-0.05 everywhere: its relative step does not care about outliers.

## Second-order implications
1. **The feature ring does not need compressing; fold fc instead.** The engine stages 5 (RedHat) or 4 (incoai) parts in f32 per
   token, then catchUp runs fc and stores only drafter k/v [S Drafter.swift read()]. fc is linear, so draft_keep could add W_p x_p
   into one 2304 accumulator per token: 9 KiB f32 (4.5 KiB bf16) instead of 45 KiB, exact up to sum order [E]. Cost: the
   2304x2304 gemm per part moves into the check step (5.3 M MAC per part per token [E]).
2. **If something must be quantised, quantise hn, not the taps.** hn has no massive dims; plain int8 per-row gives 0.011-0.014
   [M], better than any tap scheme (best 0.017-0.023), at 2.3 KB/token vs ~11.6 KB for 5 parts at int8+K16 [E arithmetic].
   For a 512-row ring: 1.1 MiB vs 22.5 MiB f32 features per sequence [E]. This is what makes B rings cheap for batching.
3. **Per-tap storage cost per token (2304 dims)** [E arithmetic]: f32 9216 B, bf16 4608, fp8 2304, int8_row 2308,
   int8_row + 16 static bf16 dims ~2324 (no index needed, ids static), int4g32 + 8 dims ~1312 (error 0.12-0.18: too lossy).
   int8_row + K16 is the best tap format: 4x smaller than f32, 0.012-0.019 error. Use it where taps must cross a wire
   (target and drafter on different devices/nodes, pipeline hand-off): 11.6 KB/token for RedHat's 5 parts.
4. **Static per-dim (per-channel) scales are dangerous**: they clip tokens unlike the calibration texts; chat template tokens
   give hn error 0.095 and worst-token cos 0.956 [M]. Per-row scale + static outlier ids is robust because only the ids need to
   transfer, and they do (top-1 fixed across all texts at t04/t22/t40).
5. **Mean removal helps less than outlier carving** (mu_int8_row 0.022-0.035 vs K=8 0.015-0.022; t46 is the exception, 0.032 vs
   0.041, because its massive pool is wider). K=16 beats both everywhere.
6. **Massive dims are a shared coordinate system of the residual stream** (378/2230/1943/2027 across prelude, loop and coda),
   and the drafter's fc learned to give them small weights on the late taps. A pass-count or folding change that moves these
   offsets (loop-states: the B3^2 rotation shifts them to 924/940) changes the tap mean, which the fc largely ignores, more than
   the token-specific part [E]. Pre-normalising taps (drafter-taps idea b) would mostly rescale those offset dims.
7. Error budget [E]: every int8+outlier option sits at ~8-10x the bf16 floor of hn (0.002) and worst-token cos >= 0.9993. Whether
   that moves acceptance is unmeasured: needs an engine acceptance run with fake-quantised taps (GPU, not done here).

## Caveats
- n = 7 texts, 39-64 tokens each (16 for two); calibration for outlier ids/means uses the other 6 texts only.
- Per-tensor scales are calibrated on the same text (best case); a fixed serving scale would do worse.
- No acceptance measurement, only vector error; incoai fc not available, so t04/t22 have no fc-side numbers.
- RedHat aux-id -> tap mapping is the engine's reading (pilot caveat 2). Taps are block partials (pilot caveat 1).
