# GAP-MOD-03 — MXFP8 (layers 20–23) layout and dtype [M+S]

**Status: closed**.

## Actual checkpoint tensors [M]
- Layer20/23 `mlp.experts.w13_weight` F8_E4M3[128,2304,2304]; `w13_weight_scale` **U8[128,2304,72]**.
- Layer20/23 `w2_weight` F8_E4M3[128,2304,1152]; `w2_weight_scale` **U8[128,2304,36]**.
- No `_amax` or `_outer_scale_denominator` tensors exist for MXFP8 layers (header + hf_quant_config).
- Stored scales are **per row and per 32-column K block**, one UE8M0 byte each: 72 = 2304/32, 36 = 1152/32. This is **not** replicated across 32 rows despite `hf_quant_config.json` group 3 declaring `weight_block_shape: [32,32]` (group attributes: `format=mxfp8_e4m3, block_size=32, scale_dtype=ue8m0, rounding=nearest, weight_transform=mxfp8_nearest`).
  - Verified from actual bytes: layer20 `w13_weight_scale` = 21,233,664 B; rows 0 and 1 inside every 32-row group differ; all 2304 rows per expert unique; first16 bytes `[115,115,114,114,114,114,114,114,114,114,114,114,114,114,114,115]` → exponents 2^-12/2^-13; layer23 differs. Layer20 `w2_weight_scale` = 10,616,832 B, first16 `[115,114,115,115,114,114,115,114,115,115,115,114,114,115,115,114]`.
  - llama.cpp conversion (`conversion/inkling2.py:175-182`) independently computes stored block `(1,32)` from actual shapes and warns that config `[32,32]` conflicts; SGLang loader `srt/models/inkling_common/inkling2_moe.py:208-224` creates scale shape `*shape[:-1], shape[-1]//32` and validates `weight_block_shape in ([1,32],[32,32])` in `srt/layers/quantization/inkling2.py:65-66`.

## Scale value meaning and weight dequant [S+M]
- Scale byte is UE8M0 exponent: dequant factor `2**(byte - 127)` for byte 1..254; byte 0 means 2^-127; byte 255 is NaN/invalid (llama.cpp conversion raises on 255, lines 55-62; SGLang `_ue8m0` `inkling2_experts_sm90.py:197-202` maps 0→2^-127, else bitcast `(e<<23)`).
- Weight dequant: `W[e,n,k] = e4m3(weight[e,n,k]) * 2**(scale[e,n, floor(k/32)] - 127)`; no outer amax/denominator (`llama/conversion/inkling2.py:54-62`). Sample actual weights layer20 first bytes `6e64695a...` decode to E4M3 values [112,48,72,20,224,-9,-144,0.6875] (pre-scale; tiny/negative allowed).
- Weights stored with `weight_transform=mxfp8_nearest`; no packing/padding (F8E4M3 one byte/value).

## Activation quantisation X2 [S]
- `srt/models/inkling_common/inkling2_moe.py:58-74` `_mxfp8_block`: group 32 values by 32; `amax=max(abs)`; `raw_scale=amax*(1/448)`; `exponent=((bits(raw)+0x7FFFFF)&0x7F800000)>>23`, clamp ≤254, raw≤2^-127→0, NaN→255; `scale=max(bitcast(e<<23),2^-127)`; `inverse=2^127 if e==0 else rcp_rn(scale)` (0 if e=255); `values=clip(groups*inverse,-448,448).to(float8e4nv)`. Weight scales are static UE8M0; activation scales are computed per 32-block (no outer scale). GEMM `y=bf(acc)` via `tl.dot_scaled` or sm120 grouped GEMM; no extra scale (refmath X3-X6 consistent).
- Refinement to refmath X2: use `amax * (1/448)` (rounded constant), `inverse=rcp_rn(scale)` multiply, not `x·2^(127-e)` division/`pow`; special e=0/255 handling as above; Triton float8 cast rounding RNE assumed (not separately verified).

## What remains
- Coordinator should correct refmath X1's "presumably replicated" sentence to "per-row stored scales; config block_shape [32,32] conflicts with actual shapes (1,32)".
