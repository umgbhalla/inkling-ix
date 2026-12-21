# Inkling-2-Mini-Base: reference math for the text forward pass (refmath v1)

**Source:** SGLang PR sgl-project/sglang#51926, head `zcnrex/sglang@ffc106df9d1c59cc5e950f26fb728d363344e635`. The files I fetched are in `/private/tmp/claude-501/s/418748911588/scratchpad/refsrc/` (path with "/" written as "__"). The HF checkpoint metadata is in `/private/tmp/claude-501/s/418748911588/scratchpad/hfcfg/` (config.json, hf_quant_config.json, the safetensors header, and a few scalar tensors I read with byte-range requests).

**Warning:** `scratchpad/sgl/inkling2.py` is corrupted. Its lines 1–367 are `configs/inkling2.py`, and from line 368 on it is only the tail of `models/inkling2.py`. Use `refsrc/python__sglang__srt__models__inkling2.py` instead.

**Abbreviations** (all paths are under `python/sglang/` at the sha above):
M=srt/models/inkling2.py · CFG=srt/configs/inkling2.py · ATT=srt/models/inkling_common/inkling2_attn.py · AR=srt/models/inkling_common/inkling2_attn_res.py · ARK=kernels/ops/attention/inkling2_attn_res.py · LOOP=srt/models/inkling_common/inkling2_loop.py · LOOPK=kernels/ops/elementwise/inkling2_loop.py · SCV=srt/models/inkling_common/inkling2_sconv.py · SCK=kernels/ops/mamba/inkling2_sconv.py · AK=kernels/ops/attention/inkling2_attn.py · IA=srt/models/inkling_common/attn.py · QC=kernels/ops/layernorm/inkling2_qk_l2_clip.py · CU=kernels/ops/layernorm/inkling2_cute_utils.py · RN=kernels/ops/layernorm/inkling2_rms_norm.py · NORM=srt/models/inkling_common/inkling2_norm.py · MOE=srt/models/inkling_common/inkling2_moe.py · RT=kernels/ops/moe/inkling2_route.py · IM=srt/models/inkling_common/moe.py · KM=kernels/ops/moe/inkling2_moe.py · RQ=kernels/jit/csrc/inkling2/routed_quant.cuh · RQ120=kernels/jit/csrc/inkling2/routed_quant_sm120.cuh · QCFG=srt/layers/quantization/inkling2.py · AP=kernels/ops/attention/inkling2_attn_prologue.py · T1=test/registered/unit/models/test_inkling2_attention_kernels.py · LT=test/registered/kernels/ops/elementwise/test_inkling2_loop.py · HFC=hfcfg/config.json · HQ=hfcfg/hf_quant_config.json · HDR=safetensors header.

## 0. Constants and notation

From HFC text_config: H=2304, Hq=24, Hkv=8, G=Hq/Hkv=3, D=128, d_rel=16, R=rel_extent=1024, sliding_window_size=1024, W=sconv_kernel_size=4, 24 physical layers, local_layer_ids = all layers except **𝔾={5,11,17,23}** (the global layers), n_layers_per_attn_res_block=6, attn_res_normalize_values=true, E=128 routed experts, top-k K=8, intermediate I=1152, route_scale=8, mlp_gate_softcap c_g=4, mlp_up_softcap c_u=25, final softcap 30, ε=1e-6, qk threshold θ_qk=22.627416997969522 (=16√2), θ_rel=8.0, log_scaling_n_floor=**8192** (the code default is 128000, CFG; the config value wins), α=0.1, loop core [6,18), num_passes P=3, gate_rank r=64, is_varloop=false. vocab_size=201024 is the padded size; unpadded_vocab_size=200058.

**There is no RoPE.** ATT has no rotary embedding. Position reaches the model only through the relative-bias table (distances below 1024), the causal short convolutions, causal masking, and the log-length factor τ on global layers. At distances ≥ 1024, global attention sees no position information.

**Notation.**
- bf(x): round to bf16, nearest-even.
- All arithmetic is in f32 unless marked otherwise. ⊙ is the elementwise product. σ is the logistic sigmoid.
- rstd(x) = (Σx²/n + ε)^(-1/2), taken over the last dimension of size n.
- RMSN(x; w) = bf(x·rstd(x)·w), computed in f32 (RN:213-231, CU:285-286). The default eps is ε. There is no pre-affine (HFC; CFG defaults pre_norm_pre_affine=False).

**Visit index** (M:384-422): prelude ℓ∈[0,6) has v=ℓ. Pass p∈{0,1,2} at ℓ∈[6,18) has v=6+12p+(ℓ−6). Coda ℓ∈[18,24) has v=42+(ℓ−18). Total 48 visits.

**KV-cache layer** of visit (ℓ,p): ℓ if p=0, else 24+12(p−1)+(ℓ−6) (CFG:194-209). Share-cache is disabled for this checkpoint: configure_loop raises for non-varloop checkpoints (CFG configure_loop; _check_num_passes needs ≥2, CFG:174-178).

**Conv-state layer** of a visit: the same mapping. Every visit keeps its own conv state.

## 1. Embedding

(E1) For each token t with id i_t: x0_t = RMSN(embed.weight[i_t]; embed_norm.weight) ∈ bf16^H. Tensors: `model.llm.embed.weight` BF16[201024,2304] and `model.llm.embed_norm.weight` BF16[2304] (HDR). Source: M:330-331. If input_embeds are passed instead, embed_norm is also applied (M forward of Inkling2ForConditionalGeneration).

## 2. AttnRes operator (depth-wise softmax over blocks)

AR(S_0..S_{N−1}; addend a; queries Q∈f32^{n_q×H}; normalize) → f32^{n_q×H}. Source: ARK:148-283 and 554-669, wrapper ARK:796-837, scaled queries AR:26-30 and 75-83.

- (A1) x_n = f32(S_n), with S_n bf16. If an addend is given, the last source is x_{N−1} = f32(S_{N−1}) + f32(a), one f32 add (ARK:185-188).
- (A2) r_n = (Σ_c x_n[c]²/H + 1e-6)^(-1/2). The eps 1e-6 is hard-coded at ARK:833 and the rsqrt is at ARK:567.
- (A3) q̃_i = q_i·H^(-1/2) in f32, precomputed once (AR:80).
- (A4) ℓ_{n,i} = (Σ_c x_n[c]·q̃_i[c])·r_n (ARK:616). The logits **always** use the RMS-normalized source.
- (A5) π_{n,i} = exp(ℓ_{n,i} − max_n ℓ_{·,i}) / Σ_n exp(…) (ARK:612-625).
- (A6) out_i = Σ_n π_{n,i}·v_n, where v_n = r_n·x_n if normalize else x_n. For this model normalize = true.

**Numerics.**
- The kernel computes out_i = (Σ_n (e_{n,i}·r_n)·x_n)·(1/Σ_n e_{n,i}), where e = exp(ℓ−max), with round-to-nearest fma/fmul (ARK:262, 664).
- Reductions go per-thread, then per-warp, then across warps, in a fixed order.
- exp is non-fastmath.

**Decomposition** (for the Goodfire analysis): out_i = Σ_n c_{n,i}·S_n with c_{n,i} = π_{n,i}·r_n. This is an exact linear decomposition of every layer input over the stored blocks (embedding, block sums, current partial).

## 3. Residual state

The state is (𝔅, P). 𝔅 is a list of bf16[T,H] blocks and P is a bf16[T,H] partial (AR:115-183).
- Init: 𝔅=[], P=x0 (M:354).
- block boundary(ℓ) ⇔ ℓ mod 6 = 0 (AR:96-97).

Query tensors, all F32 (HDR, HQ group 0):
- `attn_res.attn_queries.{j}` for j=ℓ−1, ℓ≥1. Shape [2304] for local layers; [3,2304] for global layers (rows = q,k,v streams) (AR:55-65).
- `attn_res.mlp_queries.{ℓ}` [2304].
- `attn_res.output_query` [2304].

## 4. One layer visit (ℓ, p, bank)

All tensor names are under `model.llm.layers.{ℓ}.`

### 4.1 Attention input streams (AR:120-131)
- (L1) If 𝔅=[] (only at ℓ=0): s = (P) for local layers, (P,P,P) for global layers.
- Otherwise s = AR(𝔅, P; Q=attn_queries[ℓ−1]; norm). That is 1 stream for local layers and 3 streams (q,k,v) for global layers, each f32[T,H].

### 4.2 Loop message mix, attention side (only ℓ∈[6,18) with p≥1) (M:122-134, LOOP:51-67, LOOPK)
- Let j=ℓ−6 and λ∈{attn,k,v} (CONTROLLER_MODULES order, LOOP:9).
- (L2) Local layers: s ← (s,s,s). Global layers: s = (s_q,s_k,s_v).
- (L3) Message: m_λ = AR(bank; Q=Mq[j,λ]; normalize=true), with bank = 2 sources (§5). Mq[j] = 4×H stacked as (attn=queries[2j], k=kv_queries[2j], v=kv_queries[2j+1], mlp=queries[2j+1]), times H^(-1/2) (LOOP:37-43). The raw tensors are `model.llm.middle_cycle_cross_pass_queries` and `…_kv_queries`, F32[24,2304].
- (L4) Controller CTRL_λ(d, m) with weights `controllers.{λ}.down_weight` BF16[64,4608], `gain_weight` BF16[2304,64], and `forget_weight` BF16[2304,64]:
  - n = [bf(d·rstd(d)) ; bf(m·rstd(m))] ∈ bf16^{4608}, with ε=1e-6 and the division done as div_rn.
  - h = bf(down·n) ∈ bf16^{64}, f32 accumulation. The K dimension is split into 1024-wide groups, and group partials are summed in group order (LOOPK:_controller_down).
  - γ = tanh(gain·h), φ = tanh(forget·h), f32. The dot products are in f32. Triton tl.dot on bf16 inputs gives f32 accumulation.
  - out = (1−φ)⊙d + γ⊙m, f32.
  - Reading against Goodfire's terms: **keep = 1−tanh(forget·h)** and **gain = tanh(gain·h)**. Now [S]: the Goodfire appendix states z = P[RMSNorm(x); RMSNorm(m)], κ = 1−tanh(Fz), γ = tanh(Gz), P ∈ R^{64×2d}, F,G ∈ R^{d×64} [S https://www.goodfire.com/research/interpreting-inkling-2-mini#architecture-details]; HF names forget_weight→forget_gate_proj, gain_weight→message_gate_proj with op (1 − forget_gate)·h + message_gate·m [S https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/models/inkling2_loop/modular_inkling2_loop.py#L173-L190].
  - Reference chain: LT:_reference.
- (L5) s_λ ← CTRL_λ(s_λ, m_λ).

### 4.3 Input norms (M:122-151)
- Local layers, p=0: one source, ξ = RMSN(s; `attn_norm.weight`), and q=k=v sources are all ξ.
- Local layers, p≥1: three sources ξ_λ = RMSN(s_λ; attn_norm.weight), using the same weight for each.
- Global layers: ξ_q = RMSN(s_q; `q_input_norm.weight`), ξ_k = RMSN(s_k; `k_input_norm`), ξ_v = RMSN(s_v; `v_input_norm`).
- All outputs are bf16.

### 4.4 Projections (ATT:139-156, 419-441; M load_weights packs wq_du, wk_dv, wv_dv, wr_du, gate_attn, attn_sink_proj into qkvr in that order)
- (L6) q = bf(ξ_q·wq_duᵀ) [T,3072].
- k_raw = bf(ξ_k·wk_dvᵀ) [T,1024].
- v_raw = bf(ξ_v·wv_dvᵀ) [T,1024].
- r = bf(ξ_q·wr_duᵀ) [T,384 = 24×16].
- g = bf(ξ_q·gate_attnᵀ) [T,3072].
- z = bf(ξ_q·attn_sink_projᵀ) [T,24].
- There are no biases (q_bias = o_bias = false).
- **r, g and the sink logits z come from the q-stream.**

### 4.5 K/V short convolution (ATT:305-318, SCV:83-126, SCK:26-183, 414-525)
- The conv input sequence x_s is k_raw (or v_raw). For s before the current chunk start, x_s is read from the conv state, which holds the last 3 raw inputs. With no initial state, it is 0.
- (L7) Static conv (local layers; weight `attn.k_sconv.weight` BF16[1024,1,4] → w[c,τ]):
  - y_t[c] = bf( 5^(-1/2) · ( Σ_{τ=0..3} bf(w[c,τ])·x_{t−3+τ}[c] + x_t[c] ) ).
  - Order: fma over τ=0..3 (lag 3→0), then + current, then × scale (SCK:89-150). The scale (2·0+W+1)^(-1/2) = 1/√5 (SCK:433). use_residual = true (base class default, sconv.py:55).
- (L8) Dynamic conv (global layers; `k_sconv.static_w` BF16[4,1024] indexed [lag,c], and `k_sconv.weight_proj` BF16[32,2304]):
  - a_t = bf(ξ_k,t · weight_projᵀ) reshaped [8 heads, 4 lags]. The v conv uses ξ_v.
  - y_t[c] = bf( 3^(-1) · ( Σ_{lag=0..3} (static_w[lag,c] + a_t[c//128, lag])·x_{t−lag}[c] + x_t[c] ) ).
  - Here lag 0 is the current token and is evaluated first (acc = value·weight), then lags 1..3 are fma'd. Scale = (2W+1)^(-1/2) = 1/3.
  - **Index conventions differ:** the static local weight has its last tap = current token, while the dynamic static_w has row 0 = current token.
- The conv-state update is in §7.

### 4.6 Log-length factor (global layers only) (ATT:319-325, AK:328-361)
- (L9) τ_t = 1 + 0.1·ln(max((pos_t+1)/8192, 1)) in f32, where pos_t is the 0-based absolute position.
- Local layers use τ ≡ none (no scaling).

### 4.7 L2 clips and value norm (ATT:82-110, 326-336; QC:147-178; CU:290-301)
- ClipS(x; scale; θ; τ) per head-row:
  - x' = x⊙scale (f32). k has no scale.
  - ν = ‖x'‖₂ = S·rsqrt(S) for S=Σx'², with ν=0 if S=0.
  - κ = min(1, θ/(ν+1e-6)).
  - y = bf(x'·κ). If τ is present, y = bf(bf(x'·κ)·τ) (double rounding).
- (L10) q̂ = ClipS(q[T,24,128]; `attn.q_l2_clip.scale` BF16[24,128]; θ_qk; τ).
- (L11) k̂ = ClipS(y_k[T,8,128]; none; θ_qk; none).
- (L12) v̂ = bf(y_v·rstd₁₂₈(y_v)), RMSNorm per head with no gamma and ε=1e-6 (ATT:192-197, 331-332).
- (L13) r̂ = ClipS(r[T,24,16]; `attn.rel_l2_clip.scale` BF16[24,16]; θ_rel; τ).

### 4.8 Relative bias (IA:183-253; ATT:533)
- (L14) Bias[t,h,δ] = bf(Σ_{d<16} r̂[t,h,d]·proj[d,δ]) for δ∈[0,1024), where proj is `attn.rel_logits_proj.proj` BF16[16,1024].
- The tau path in RelLogitsProj.forward is **not** used, because τ was already folded into r̂ in L13.

### 4.9 Attention (FA4; reference T1:244-277; window M:540-542, ATT:241)
- (L15) For query t (position i) and key j (position i_j): s_{t,h,j} = 128^(-1/2)·⟨q̂_{t,h}, k̂_{j,⌊h/3⌋}⟩ + β, where β = Bias[t,h,i−i_j] if 0≤i−i_j<1024, else 0.
  - The key must satisfy i_j ≤ i (causal).
  - Local layers also require i−i_j ≤ 1023 (window_size_left = 1023, so 1024 keys including self).
  - Keys/values are the cached k̂, v̂ of this **cache layer (ℓ,p)** for all earlier tokens of the sequence.
- (L16) o_{t,h} = Σ_j softmax_j(s)·v̂_j (output f32); lse_{t,h} = ln Σ_j e^{s}.
- (L17) Gate and sink (AK:42-74): a_{t,h,:} = bf( o ⊙ σ(g_{t,h,:}) · σ(lse_{t,h} − z_{t,h}) ).
  - Equivalent form: a zero-value sink token with logit z_{t,h} that depends on the input.
  - σ uses ex2.approx and rcp.approx (AK:16-38).
- (L18) attn = bf(a[T,3072]·wo_udᵀ) [T,2304].
- (L19) A = Conv_static(attn; `attn_sconv.weight` BF16[2304,1,4]), using L7 with C=2304 and its own conv state (stream ATTN).

### 4.10 MLP input (AR:133-158; M:167-186)
- (L20) If ℓ is not a boundary: u = AR(𝔅 ∪ [P] with addend A; Q=mlp_queries[ℓ]). P+A is formed in f32 inside the kernel and is **not** rounded.
- If ℓ is a boundary: u = AR(𝔅 ++ [P, A]; Q=mlp_queries[ℓ]). A is a separate source.
- (L21) For ℓ∈core with p≥1: u ← CTRL_mlp(u, m_mlp), where m_mlp = AR(bank; Mq[j,mlp]; norm).
- (L22) û = RMSN(u; `mlp_norm.weight`) bf16.

### 4.11 Router (MOE:105-140; RT:49-116; IM:138-175)
- (L23) ζ = W_g·û in f32, with W_g = `mlp.gate.weight` BF16[128,2304]. For small batches it is computed as 1024-wide K-group partials summed in group order (k-group dispatch: MOE:127-130, RT:69-71).
- (L24) sel_e = σ(ζ_e) + b_e, with b = `mlp.gate.bias` F32[128] and σ = 1/(1+exp(−ζ)) using div_rn.
  - Top-8 by sel. Ties go to the **lower expert index** (key = bits(sel)<<16 | (BLOCK_N−col), RT:77-78).
  - Slots are ordered by descending sel.
- (L25) The weights use **unbiased** logits:
  - λ_e = logsigmoid(ζ_e) = min(ζ,0) − log1p(exp(−|ζ|)).
  - γ_k = 8·exp(λ_k − (max λ + ln Σ_slots exp(λ−max))) = 8·σ(ζ_k)/Σ_{k'}σ(ζ_{k'}).
  - The Σ order is ((0+2)+(1+3))+((4+6)+(5+7)) (RT:101-116). global_scale = 1.

### 4.12 Experts (gammas are applied INSIDE the SwiGLU; the combine uses unit weights)
**Reference op** (MOE:79-93; RQ:249-267): for expert e = e_k and h13 = W13_e·x,
- g_j = h13[2j], u_j = h13[2j+1] (w13 rows are interleaved gate/up; inference_moe_w13_interleaved=True in CFG).
- act_j = (4·tanh(g_j/4)) · σ(g_j) · (25·tanh(u_j/25)) · γ_k. Note that σ uses the **uncapped** g.
- y_e = W2_e·act.

**NVFP4 experts** (layers 0–19; HQ group 2: format nvfp4_e2m1, block 16, e4m3 scale, amax_type per_token, scale_selection_rule fouroversix_mae).

Tensors:
- `mlp.experts.w13_weight` U8[128,2304,1152]
- `w13_weight_scale` F8E4M3[128,2304,144]
- `w13_weight_amax` F32[128]
- `w13_weight_outer_scale_denominator` F32[1] = **2688** (= 6·448). I read it from layers 0 and 19.
- w2: U8[128,2304,576], scale [128,2304,72], amax, and denominator, likewise.

Steps:
- (Q1) Weight dequant: W[e,n,k] = e2m1(nib(e,n,k))·e4m3(scale[e,n,⌊k/16⌋])·amax[e]/denom.
  - The nibble order (low nibble = even k) was inferred from activation packing (RQ:29-37). Now second-source [S], not yet [M]: llama.cpp converter (low nibble = even column, E4M3 scale per 16 cols × amax[e]/denominator) [S conversion/inkling2.py L33-85 @7eac9b583139229f67dffd2c5d50f007d6ced695], HF transformers (even element in low nibble) [S https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/core_model_loading.py#L836-L873], community byte study on Inkling-2-Small [unverified, https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/9].
  - The e2m1 code set is {0,0.5,1,1.5,2,3,4,6} with a sign bit.
- (Q2) Activation quant Q4(x) per row (RQ:40-82):
  - A = max|x| over the whole row.
  - enc = min(1536/A, FLT_MAX), dec = 1/enc, outer = A/1536.
  - For each 16-block b with bm = max|x_b|:
    - s6 = e4m3_rn_sat(min(bm·enc/6, 448)), s4 = e4m3_rn_sat(min(bm·enc/4, 448)).
    - q6_i = e2m1_rn_sat(x_i/(s6·dec)), and q4 likewise.
    - err_s = Σ|q_s·s·outer − x| (pairwise tree order).
    - Choose s4 iff err4 < err6 (strict).
  - Result: x ≈ q·s·A/1536.
- (Q3) h13[n] = bf( (Σ_k q_x s_x · q_w s_w) · (A_x·amax13[e]) · rcp_rn(1536·denom13) ).
  - Accumulation is f32 (GEMM internals unknown). The scale formula is at KM:144-148 and RQ:292, 307.
  - **Path dependence:** on SM100 the f32 accumulator is scaled and then rounded (RQ:311). On SM120 the GEMM emits bf16 first, so rounding happens twice (RQ120:133-139).
- (Q4) act_j = bf(capped_swiglu(bf h13[2j], bf h13[2j+1], γ_k)).
  - Approximations in hardware: tanh.approx, and ex2.approx/rcp.approx for σ (RQ:249-267).
- (Q5) Second quant: Q4(act) with A_h = max|act| over 1152 values.
- (Q6) y_e = bf( acc2 · A_h·amax2[e]·rcp_rn(1536·denom2) ) [2304] (KM:350-382).

**MXFP8 experts** (layers 20–23; HQ group 3: mxfp8_e4m3, block 32, ue8m0, nearest; weight_block_shape [32,32]).

Tensors:
- w13_weight F8E4M3[128,2304,2304] with scale U8[128,2304,72].
- w2 F8E4M3[128,2304,1152] with scale U8[128,2304,36].

Steps:
- (X1) W[e,n,k] = e4m3(w)·2^(scale[e,n,⌊k/32⌋]−127).
  - The stored scale has one entry per (row, 32-col block), even though the block shape is declared [32,32]. Two engines decode it per row with no replication: HF values.view(*scale.shape,32)·2^(scale−127) [S https://github.com/huggingface/transformers/blob/8baeebb3a58b8f6798141dbc0cfd1eca3352c7d6/src/transformers/core_model_loading.py#L866-L869]; llama.cpp asserts stored block (1,32) and warns on the [32,32] declaration [S conversion/inkling2.py L55-62, L175-182 @7eac9b58]. Still [S], not [M].
- (X2) Activation quant per 32-block (KM:59-74; RQ:330-354):
  - raw = amax/448.
  - e = ceil-exponent(raw) = ((bits(raw)+0x7FFFFF) & 0x7F800000)>>23, clamped to ≤254. e=0 if raw ≤ 2^-127, and e=255 if raw is NaN.
  - value = e4m3_rn_sat(clip(x·2^(127−e), ±448)).
- (X3) h13 = bf(acc). There is no extra scale.
- (X4) act = bf(capped_swiglu(…)).
- (X5) Quantize act with X2.
- (X6) y_e = bf(acc2).

**Combine** (KM:351-382, 414-423):
- (L26) F_raw = Σ_{k in slot order} f32(bf(y_{e_k})).
  - Prefill stores the result bf16 (unweighted_post_reorder) or f32 (routed_partial). Decode fuses it into the epilogue (§8).
- (L27) F = Conv_static(F_raw; `mlp_sconv.weight` BF16[2304,1,4]) using L7 with its own state (stream MLP).

### 4.13 Residual update (AR:160-180; residual_add kernel; SCK:146-161)
- (L28) Non-boundary: P ← bf(((0+P)+A)+F) in f32.
- Boundary: 𝔅 ← 𝔅 ++ [P]; P ← bf(A+F).

## 5. Loop schedule (M:388-422)

1. Prelude: ℓ=0..5 at p=0. After the prelude, 𝔅=[x0] (appended at ℓ=0) and P=B1. Save (P_pre, 𝔅_pre) = (B1, [x0]).
2. For p=0,1,2:
   - If p≥1: bank_p = (𝔅[2], P), taken from the previous pass's final state. That is B2^(p−1) (the sum of layers 6–11) and B3^(p−1) (layers 12–17).
   - Reset 𝔅 = [x0], P = B1. **Each pass restarts from the prelude stream.** Later passes see earlier passes **only through messages** and through their own per-pass KV/conv state of earlier tokens.
   - Run ℓ=6..17 with messages = bank_p (none for p=0). Pass 0 is unmixed.
3. Coda: ℓ=18..23 with no messages, operating on the pass-2 state.
4. Final state: 𝔅 = [x0, B1, B2², B3²], P = B4.

## 6. Output head (M:361, 246-271; HQ group 4)

- (O1) y = RMSN(AR(𝔅, P; output_query; norm); `norm.weight`) bf16.
- (O2) logits = y·unembedᵀ in **f32** (`unembed.weight` BF16[201024,2304], fwd_output_dtype float32 → use_fp32_lm_head).
- (O3) logits ← 30·tanh(logits/30). This is applied per vocab shard before the gather (M:231-257). The fused-kernel precision is unknown.
- (O4) logits[200058:201024] = −∞. config.vocab_size becomes the unpadded value (configs/inkling.py:128-139; M:270).
- Sampling defaults: temperature 1.0, eos 199999 (generation_config).

## 7. Per-sequence state

**KV cache**: 48 cache layers, k̂ and v̂ in bf16 (the default; an MXFP8 KV option exists, ATT:464).
- 8 global visits (ℓ5; ℓ11 and ℓ17 ×3; ℓ23) keep the full history: 8·2·8·128·2 B = 32 KiB/token.
- 40 local visits need only the last 1023 keys plus the current one: 40·4 KiB·1024 ≈ 160 MiB/sequence at full window.

**Conv state per visit** (48 visits): the last 3 raw inputs of each of 4 streams.
- k_raw and v_raw: [3,1024] each.
- attn and mlp: [3,2304] each.
- Per visit: 19968 elements ≈ 39 KiB at bf16. Per sequence: ≈1.83 MiB (estimate; the cache dtype is assumed bf16, as in the T1:203 tests).
- Update after a chunk ending at token t: state = (x_{t−2}, x_{t−1}, x_t) (SCK:162-182; update_sconv_cache for extend).
- Padding rows (slot 0) never read or write state (SCK:76-78).

**Messages are not state**: they are recomputed per token from the same token's earlier passes.

## 8. Prefill vs decode differences (same math, different rounding/approximation paths)

1. **Attention prologue.** Decode, and also verify, uses the fused attention_prologue (AP).
   - It computes the conv, the L2 clips with **rsqrt.approx** (AP:16-21, 80), v-norm via fma(total, 1/128, ε) with rsqrt.approx (AP:107), and compact rel bias.
   - Prefill uses separate CuTe kernels (QC/CU, exact rsqrt) and a full [T,24,1024] bias.
   - The tau rounding order matches. Results may differ in the last ulp.
2. **Attention.** Prefill uses FA4 plus gate_sink (Triton for <64 rows, CUDA otherwise; AK:12-13, 270-325). Decode uses split-KV partials combined with ex2.approx.ftz and rcp.approx.ftz (AK:90-153) and may pad GQA groups to 4 heads (ATT:251-254); the padding is semantically inert.
3. **MoE combine + mlp_sconv + residual.** In decode these are one epilogue (M:193-205; SCK:528-617).
   - The top-k rows are summed in f32 and rounded to bf16 (round_bf16 when the rows are f32).
   - Then conv, then y=bf(conv), then out = bf(P+A+y) or bf(A+y).
   - Prefill does the combine, then sconv (bf16 output), then residual_add. These are mathematically equal; double-rounding points can differ.
4. **Router and linear split-K.** The 1024-wide K-group path is used only for small batches (uses_k_groups, inkling2_linear.py:234-244). Large prefill uses ordinary GEMMs. This affects rounding only.
5. **NVFP4 w13 output** precision is platform dependent (§4.12 Q3).
6. **MLP row slicing** (local_input_rows) applies only under EP/TP and is disabled when messages are present (M:172-177). It is irrelevant on one device.

## 9. Ambiguities / unknowns (flagged)

- Weight nibble order for NVFP4 (Q1): two independent engines agree on low nibble = even element [S llama.cpp conversion/inkling2.py L42-44 @7eac9b58; HF core_model_loading.py#L836-L873 @8baeebb3]; byte-level [M] pending.
- MXFP8 [32,32] blocks vs per-row stored scales (X1): HF and llama.cpp both decode one ue8m0 scale per (row, 32 cols), no replication [S, see §X1 above]; [M] pending.
- Conv-state and KV dtypes: bf16 assumed (the defaults). MXFP8 KV is optional and non-default.
- FA4 internal exp2/log2e scaling and accumulation precision: unknown. The Lean spec should use exact real softmax plus a tolerance.
- Transcendentals use hardware approximations (ex2/rcp/tanh/rsqrt .approx). The Lean "ideal" semantics should use ℝ functions; a "bit model" needs PTX-level specs. This is not provided here.
- The activation fake-quantization (Q2/X2) is **mandated by the checkpoint** (HQ required_activation_quantization). A Lean spec needs two levels: ideal ℝ math, and the quantized W4A4/W8A8 semantics. The quantized one matches training: TML states expert activations were NVFP4-quantized with Four Over Six and per-token outer scales (weights per-expert outer scales, no 4/6) on all forward passes from pretraining through RL, the last 1/6 of layers (final 4) in MXFP8, and weights are deployed in the trained precision [S https://thinkingmachines.ai/blog/end-to-end-4-bit-training/ ; https://thinkingmachines.ai/news/inkling-2-mini/]. So the quantized semantics is the primary "as trained" spec and ideal ℝ is secondary. Exact constant equivalence with SGLang (1536, 4/6 tie rule) still to verify.
- The fouroversix tie rule: s6 is kept when err4 == err6.
- AR on an all-zero source gives r = 1000 (eps-dominated). This is well-defined but worth a Lean lemma.
- Positions: τ uses the absolute positions tensor, and rel bias uses index distance. These agree for plain text with contiguous positions.
- How the vision path interacts is out of scope.
- Base vs Instruct: training stages documented. Base = checkpoint at the end of healing (experts pruned 384→128 in midtraining, then distillation from a larger internal base); Instruct adds SFT, 2.2T tokens of RL over 2,000 steps and on-policy distillation; Base trained to 512K context [S https://thinkingmachines.ai/news/inkling-2-mini-base/ ; https://thinkingmachines.ai/news/inkling-2-mini/ ; https://thinkingmachines.ai/model-card/inkling-2-mini-base/]. Config differences: eos (199999 vs 200006), model_max_length, mtp_config only [S config.json diff]. Weight-level diff unmeasured.

## 10. Numerics summary

- bf16 everywhere a stream is stored (residual P, blocks, projections, conv outputs, attention output, expert rows).
- f32 for: AttnRes outputs, message/controller outputs, router logits, attention scores/output/lse, final logits.
- All eps values = 1e-6 (rms_norm_eps, attn_res 1e-6, clip 1e-6, controller 1e-6).
- AR scaling is H^(-1/2) on the queries, and the attention scale is 128^(-1/2).
- Conv scales are 1/√5 (static) and 1/3 (dynamic).
- NVFP4 constants are 1536 = 6·256 (activation) and 2688 = 6·448 (weight denominator).
