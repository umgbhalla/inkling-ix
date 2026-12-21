# GAP-MOD-02 — NVFP4 weight/activation layout, scales, amax, denominator [M+S]

**Status: closed** (verified from actual header/bytes + SGLang source + independent llama.cpp conversion; no full 19.5 GB download).

## Actual checkpoint tensors [M] (HTTP Range from `thinkingmachines/Inkling-2-Mini-Base/resolve/main/model-00001-of-00001.safetensors`, header 148,408 B)
Layers 0–19 NVFP4 experts:
- `mlp.experts.w13_weight` U8[128,2304,1152] (2 values/byte along K=2304; out rows 2304 = 2×intermediate 1152)
- `mlp.experts.w13_weight_scale` F8_E4M3[128,2304,144] (one E4M3 per row per 16-K block)
- `mlp.experts.w2_weight` U8[128,2304,576] (K=1152, out 2304)
- `mlp.experts.w2_weight_scale` F8_E4M3[128,2304,72]
- `mlp.experts.w13_weight_amax` F32[128] (one amax per expert); `w2_weight_amax` F32[128]
- `mlp.experts.w13_weight_outer_scale_denominator` F32[1]; `w2_...` F32[1]. Fetched actual bytes at layers 0 and 19 for w13 & w2: value **2688.0** (hex `00002845`); equal to 6·448. Amax samples layer0 w13 first 8: [0.13380408,0.13680898,0.17402565,0.17352962,0.14229299,0.16329636,0.12097812,0.19620542]; layer19 w13 range 0.1013–0.3730; w2 ranges ~0.145–0.619. Scalar tensors stored at end of the layer block.
- Symbolic constants: e2m1 codes `{0,0.5,1,1.5,2,3,4,6}` with sign (see `llama/conversion_inkling2.py:29`); E4M3FN scale decode `llama/conversion/inkling2.py:18-25`.

## Nibble order [S+M cross-check]
- **Low nibble = even k, high nibble = odd k** within each packed byte. Independent evidence:
  1. llama.cpp `conversion/inkling2.py:41-44`: `values[:,0::2]=_E2M1[packed & 15]; values[:,1::2]=_E2M1[packed>>4]`, and repack line 69-75 `nibbles = stack([packed&0x0F, packed>>4])` reshaped 16 per block.
  2. SGLang activation packing `routed_quant.cuh:29-37,57-64`: `e2m1_pack(low=x[2i], high=x[2i+1])` uses `cvt.rn.satfinite.e2m1x2.f32 b, %3(high), %2(low)`; PTX e4m3/e2m1x2 low destination byte/nibble corresponds to second source (`e4m3_round` at lines20-26 confirms `pair & 0xFF` is `v` passed as second source), and loop shifts packed byte to position i ⇒ k=2i low nibble, k=2i+1 high nibble.
- Weight dequant: `W[e,n,k] = e2m1(nib(e,n,k)) * e4m3(scale[e,n, floor(k/16)]) * amax[e] / denominator`. Note SGLang/llama dequant process scale per 16-value block, then multiply by `amax[e]/outer_scale_denominator` (llama conversion lines 41-53 multiplies block scale first, then `a/d`; ordering can affect rounding, C-mode spec should specify). Denominator is **one scalar per tensor per layer (shape [1])**, shared by all experts, not per-expert.

## Activation quantisation Q4 / fouroversix [S]
- `routed_quant.cuh:40-82` (exact order in MOD-01 E3): per-row global amax A; encoder/decoder/outer; per-16-block choose E4M3 scale s4 vs s6 minimizing absolute reconstruction error; E2M1 rounding via PTX `cvt.rn.satfinite.e2m1x2`; strict `<` chooses 4 vs 6 (tie keeps s6). Scales E4M3 RN satfinite; output packed low nibble even k.
- hf_quant_config group 2 (tensors layers 0–19 experts): `format=nvfp4_e2m1, block_size=16, rounding=nearest, scale_dtype=float8_e4m3fn, amax_type=per_token, scale_selection_rule=fouroversix_mae, weight_block_shape=[1,16], weight_scale_format=amax_denominator, weight_transform=nvfp4_nearest`.
- The constant 2688=6·448 sets weight outer scale amax/2688; 1536=6·256 sets activation outer scale A/1536; combined GEMM scale = `(A_x * amax_weight[e]) * rcp_rn(1536*denom)` (`routed_quant.cuh:292,307`; `routed_rows.cuh:64,75`).

## Residual uncertainty
- No full-precision reference tensor available to prove weight packing against ground truth; proof is cross-implementation agreement (SGLang activation pack + llama.cpp conversion/GGUF model card says NVFP4 preserved untouched).
