# GAP-MOD-01 / MOD-05 / MOD-06 — refmath audit against SGLang source [S]

**Status: MOD-01 partial** (line-by-line audit done on fetched full SGLang head `zcnrex/sglang@ffc106df`, PR #51926 merged `4817721`; errata found, cannot give two sign-offs). **MOD-05 closed** (conventions cited). **MOD-06 closed with one caveat** (prefill `cute.math.rsqrt` exactness unverified).

Source tree downloaded for all files named in spec/refmath.md into scratch `/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode/ix-rsrch/sglang/files/python/sglang/`; exact paths cited below are relative to `python/sglang/`. I did not edit spec/refmath.md.

## MOD-01 errata / mismatches proven in refmath.md v1

### E1. L23 router K-groups is wrong (already in PLAN_FINAL §2/§16 #10 but not folded)
- refmath L23: "For small batches [router] is computed as 1024-wide K-group partials summed in group order (MOE:127-130, RT:69-71)."
- Source: `srt/models/inkling_common/inkling2_moe.py:126-130` calls `uses_k_groups(x,self.weight)`; `kernels/ops/gemm/inkling2_linear.py:234-250` requires `weight.shape[1] >= 2560` (plus cap major 9/10, bf16). Router `mlp.gate.weight` is BF16[128,2304] (K=2304), so the branch is **false**; `linear(..., out_dtype=float32)` takes `torch.mm(..., out_dtype=torch.float32)` at `inkling2_linear.py:317-324`. No K-group tree in router.
- Also dense `wq_du`/`wk_dv`/`wv_dv` (K=2304) are below threshold, so no K-groups; `wo_ud` goes through RowParallelLinear, not `linear()`.

### E2. L4 controller-down grouping omits 5 groups / batch dependence / rounding path
- refmath L4: "The K dimension is split into 1024-wide groups, and group partials are summed in group order (LOOPK:_controller_down)."
- Source `kernels/ops/elementwise/inkling2_loop.py:59` `GROUPS=(K+1023)//1024` ⇒ **5** groups for K=4608 (4×1024 + 512), not 4 or 4.5. `_controller_down` lines 54-99; `split = tokens <= 4096` line 220; when split, `partial_groups=groups` else 1 (line 227); `_controller_mix` sums `hidden += load(group*T*R)` in group order 0..4 (lines 133-137), then rounds to bf16 line 137. Triton tile sizes vary with tokens/hardware (block_k 64/128/256, lines 223-227).
- Correct statement: K=4608 = four 1024 chunks + one 512 chunk, group partials summed in order 0→4; SGLang splits into separate partial buffers only for tokens≤4096, otherwise one program loops all 5; this depends on token count/backend, so 1024-group tree is a C-mode choice, not SGLang parity.

### E3. Q2 NVFP4 activation quantisation has different rounding/order than written
- refmath Q2: `enc=min(1536/A, FLT_MAX), dec=1/enc, outer=A/1536`; `s6=e4m3_rn_sat(min(bm·enc/6,448))`; `q6=e2m1_rn_sat(x_i/(s6·dec))`; error "pairwise tree order".
- Source `kernels/jit/csrc/inkling2/routed_quant.cuh:40-82`:
  - `encoder = fminf(fdiv_rn(1536,A), kFltMax)`; `decoder = fdiv_rn(1,encoder)`; `outer = fmul_rn(A, 1/1536)` (multiply by rounded float constant, not division).
  - `scale6 = e4m3_round(fminf(fmul_rn(block_max, fmul_rn(encoder, 1/6)), 448))`; `scale4 = e4m3_round(fminf(fmul_rn(block_max, fmul_rn(encoder, 0.25)),448))` — association and rounded `1/6`.
  - `inverse6 = fminf(fdiv_rn(1, fmul_rn(scale6,decoder)), kFltMax)`; `inverse4` likewise; `q = e2m1_pack(fmul_rn(x,inverse))` — reciprocal-multiply, not `x/(s·dec)`. `e2m1_pack` uses `cvt.rn.satfinite.e2m1x2.f32`.
  - error per value `abs(fsub_rn(fmul_rn(fmul_rn(r,s),outer),x))`; reduction is pairwise within lane over E=16/kSplit values (`for width=E/2..1: e[i]=add(e[2i],e[2i+1])`), then cross-lane via xor shuffles `s=1,2,...16/E` (lines 66-78). Block max is max over the 16-value block; row amax is max across blocks via `block_max_reduce` warp xor 16..1 then warp array (lines 130-143). `choose4 = e4 < e6` strict (s6 on tie) — tie rule matches refmath.
- Effect: exact bitwise C-mode differs unless these ops/order are folded.

### E4. Q3 NVFP4 scale association and SM120 double rounding under-specified
- refmath Q3: `h13=bf((Σ... )·(A_x·amax13)·rcp_rn(1536·denom))`.
- Source `routed_quant.cuh:292,307-313`: `rcp=frcp_rn(fmul_rn(1536,*denom))`; `scale=fmul_rn(fmul_rn(acc_amax[row],w_amax[expert]),rcp)`; `gate/up = bf(fmul_rn(a[2i],scale))`. Association is `acc * ((A_x*amax)*rcp)`, not `(acc*(A_x*amax))*rcp`. Consistent f32 GEMM accumulator on SM100.
- SM120 `routed_quant_sm120.cuh:126-139`: consumes **BF16 raw GEMM accumulator** (`__nv_bfloat16 const* acc`), then does the same scale multiply and rounds gate/up to BF16 again. So rounding is (raw f32 GEMM → bf16) then (scaled → bf16), two bf16 roundings; refmath's parenthetical “rounding happens twice” is right in spirit but should state raw-accumulator BF16 first then scaled BF16.

### E5. X1 MXFP8 weight scale replication claim is contradicted by actual checkpoint bytes
- refmath X1: "stored scale has one entry per (row,32-col block), even though block shape declared [32,32]. Presumably scale is replicated across 32 rows; not verified."
- Verified [M]: layer20 `w13_weight_scale` shape [128,2304,72] U8 has **2304 unique rows per expert** (e.g. rows 0 and 1 differ; all 32 rows in blocks differ; rows repeat never); same shape pattern layer20 w2 [128,2304,36] and layers 23. Checkpoint bytes fetched over HTTP Range. Also llama.cpp `conversion/inkling2.py:175-182` computes stored block = `(rows/ss[1], cols/ss[2]) = (1,32)` and logs that hf_quant_config `weight_block_shape [32,32]` conflicts with shapes. So scales are per-row per-32-K-block, **not replicated**. (This also affects X1 wording.)

### E6. X2 activation quant: multiply by 1/448 and reciprocal multiply
- refmath X2: `raw=amax/448`; `value=e4m3_rn_sat(clip(x·2^(127-e),±448))`.
- Source `srt/models/inkling_common/inkling2_moe.py:58-74`: `raw_scale = amax * (1.0/448.0)` (rounded float constant); exponent formula same `((bits(raw)+0x7FFFFF)&0x7F800000)>>23`, clamp 254, `raw<=2^-127→0`, NaN→255; `scale=max(bitcast(e<<23),2^-127)`; `inverse = 2^127 if e==0 else rcp_rn(scale)` (rcp.rn), 0 if e==255; `values=clip(groups*inverse,±448).to(float8e4nv)`. `e=0/255` special cases match; multiply-vs-power-of-two is exact for normal power-of-two scales, but `raw` multiplication rounding should be recorded; `to(float8e4nv)` rounding assumed RNE.

### E7. Items checked and found consistent [S]
- §2 AttnRes A1-A6 vs `kernels/ops/attention/inkling2_attn_res.py:185-188, 553-625, 796-837`: f32 addend unrounded; `rsqrt(mean+1e-6)` at line 833; exact exp/log latent; output normalization; scaled queries AR:26-30,75-83.
- L1-L22, L24-L28, O1-O4 spot-checked against M/CFG/ATT/AR/LOOP/LOOPK/SCV/SCK/AK/QC/CU/RN/NORM/MOE/RT/IM/KM/AP: no other mismatch found. Specifically: input_embeds wrapper applies embed_norm at `srt/models/inkling2.py:575-577` (so E1 note is true); router sigmoid `div_rn` + stable top-k key at `kernels/ops/moe/inkling2_route.py:73-85`; unbiased logsigmoid renorm reduction order `((0+2)+(1+3))+((4+6)+(5+7))` at `inkling2_route.py:101-116`; controller mix `(1-tanh(forget))*dest+tanh(gain)*message` at `inkling2_loop.py:145-150`; gate_sink `(x*σ(gate))*σ(lse-sink)` at `kernels/ops/attention/inkling2_attn.py:72-74,151-152`; residual add f32 sum then bf16 at `kernels/ops/elementwise/inkling2_residual_add.py:9-21`.
- Not proven: refmath §8.1 claim prefill CuTe kernels use "exact rsqrt" vs `cute.math.rsqrt` implementation (Python calls `cute.math.rsqrt` in `inkling2_qk_l2_clip.py`/`inkling2_rms_norm.py`); decode CUDA `prologue.cuh:29-33,42-46,310` definitely uses `rsqrt.approx.f32`. Mark as [unverified] pending CUTLASS inspection.

## MOD-05 short-conv conventions — closed [S]
- Static local conv: `sconv_kernel` (`kernels/ops/mamba/inkling2_sconv.py:90-148`) loop `tap=0..3`, `lag=W-1-tap` ⇒ tap0=lag3 oldest, tap3=lag0 current; static weight indexed `weight[col,tap]`, cast to bf16 then f32; fma tap order 0..3, then `+current`, then `*scale`; scale `(W+1)^-1/2 = 5^-1/2` (`inkling2_sconv.py:431-433`); output stored bf16. Matches refmath L7/L19.
- Dynamic global conv: `kernels/ops/mamba/inkling2_sconv.py:126-145,245-270` (`lag=tap`, tap0=current); `static_w[lag,col]` BF16 plus per-head/token `a_t=bf16(linear(ξ_source, weight_proj))` where input is the normalized attention source ξ_k/ξ_v (`inkling2_attn.py:360-375`, `inkling2_sconv.py:94-97`), reshaped `[tokens, n_heads, 4]`; tap0 is `mul` not fma, taps1..3 fma, then +current, then `*1/3`; matches refmath L8.
- State: cache shape `[slots, W-1, channels]` oldest→newest; read index `W-1-lag` (lag1 → slot2, lag3 → slot0); update shifts `[old1, old2, current]` so state after token t = `(x_{t-2},x_{t-1},x_t)` (`inkling2_sconv.py:162-182`, `prologue.cuh:264-273`); padding slot0 excluded via `slot>0` (`inkling2_sconv.py:76-78`). Weight dtype BF16 [`inkling2_attn.py` conv_args/loader]; state dtype assumed bf16 by pool/tests (not directly re-read from a state tensor).
- Refmath state sizes: 48 visits × 2*(3×1024)+2*(3×2304) elements = 1,916,928 B at bf16 = 1.828 MiB/sequence.

## MOD-06 attention residual details — closed (one caveat) [S]
- Block boundary `layer_idx % 6 == 0` (`inkling2_attn_res.py:96-97`); prelude/core/coda schedule and bank=`(B2^(p-1), B3^(p-1))` from previous pass final state verified at `srt/models/inkling2.py:388-422` and `inkling2.py:403-407`; messages not stored (recomputed).
- MLP input: non-boundary AR over blocks + partial with f32 addend `A` added inside kernel (`inkling2_attn_res.py:140-158`, `ARK:185-188`, not rounded); boundary separate `A` source (`AR:133-143`). Output AR over blocks + partial with output_query and final RMSNorm at `inkling2.py:361`.
- Cross-pass queries: `scaled_loop_queries` order `(attn=queries[2j], k=kv_queries[2j], v=kv_queries[2j+1], mlp=queries[2j+1]) × H^-1/2` (`srt/models/inkling_common/inkling2_loop.py:37-43`); controller env order `("attn","k","v","mlp")` line 9 and side rows in `inkling2_loop.py:9-10`; local p≥1 creates 3 mixed streams via `streams*3` and same attn_norm weight (`inkling2.py:122-151`).
- Caveat: decode/fused prologue uses `rsqrt.approx` in L2 clips/v-norm (`prologue.cuh`), prefill `cute.math.rsqrt` exactness unverified as above.

## What remains for MOD-01
- Fold E1–E6 into refmath v1.1; obtain second independent sign-off; resolve prefill `cute.math.rsqrt` exactness; optionally run sender's reference tests on GPU later.
