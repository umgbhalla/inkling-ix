# GAP-PERF-03 — byte model recomputed from the actual checkpoint header [M]

**Status: closed** (numbers corrected; spec/01-model.md not edited per instructions).

## Method
- URL: `https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base/resolve/main/model-00001-of-00001.safetensors`
- HTTP Range `bytes=0-7` → little-endian header length `148408` (hex `b843020000000000`); Range `bytes=8-148415` → header JSON (1,245 entries), saved in scratch `/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode/ix-rsrch/hf/safetensors_header.json`.
- File size from HF API: 19,526,019,168 B; total params 26,388,646,440. Header dtype counts: F32 247,848; BF16 1,927,217,664; F8_E4M3 4,076,863,488; U8 20,384,317,440.

## Recomputed per-token bytes [M]
Visits = layers 0..5 once + layers 6..17 three times + layers 18..23 once = 48.

| Item | Exact bytes | Decimal GB / GiB | Spec/01 says | Verdict |
|---|---:|---:|---:|---|
| Dense layer weights over 48 visits, controllers read only on p>=1 (24 controller reads) | **2,730,577,920** | 2.7306 GB / 2.543 GiB | ≈2.72 GB | spec is low by 0.0106 GB (0.39%); corrected **2.7306 GB** |
| Dense layer weights if all controller weights counted every visit (upper bound) | 2,787,201,024 | 2.7872 GB | — | subset of table above uses functional count |
| Dense layer weights excluding controllers | 2,617,331,712 | 2.6173 GB | — | — |
| Experts, top-8 per visit, summed over 48 visits | **1,839,368,982** | 1.8394 GB / 1.713 GiB | ≈1.84 GB | correct to 2 dp (**1.8394 GB**) |
| — NVFP4 visits (44 visits: layers 0–19) at 35,831,872.5 B/visit | 1,576,602,390 | 1.5766 GB | — | includes 4 B amax/w13, 4 B amax/w2 per expert; denominator F32[1] per layer amortized |
| — MXFP8 visits (4 visits: layers 20–23) at 65,691,648 B/visit | 262,766,592 | 0.2628 GB | — | weights + scales only |
| Unembed, full tensor BF16[201024,2304] | **926,318,592** | 0.9263 GB / 0.8627 GiB | ≈0.92 GB | spec 0.92 is rounded/real-vocab; full tensor is **0.9263 GB** |
| Unembed, real-vocab rows only (200058×2304×2, if padded rows skipped) | 921,867,264 | 0.9219 GB | — | saving 4,451,328 B (0.48%) |
| **Total core byte read/token** (dense functional + experts + full unembed) | **5,496,265,494** | **5.4963 GB / 5.119 GiB** | ≈5.6 GB ceiling | 5.496 GB excluding KV and tiny per-token vectors |

## Per-expert breakdown [M]
- NVFP4 layer tensor totals (layers 0–19): `w13_weight` U8[128,2304,1152] 339,738,624 B; `w13_weight_scale` F8E4M3[128,2304,144] 42,467,328 B; `w2_weight` U8[128,2304,576] 169,869,312 B; `w2_weight_scale` F8E4M3[128,2304,72] 21,233,664 B; `w13_weight_amax` F32[128] 512 B; `w2_weight_amax` F32[128] 512 B; two `*_outer_scale_denominator` F32[1] 4 B each. Layer total 573,309,960 B ⇒ per expert 4,478,984.06 B avg; top-8 = 35,831,872.5 B.
- MXFP8 layer tensor totals (layers 20–23): `w13_weight` F8E4M3[128,2304,2304] 679,477,248 B; `w13_weight_scale` U8[128,2304,72] 21,233,664 B; `w2_weight` F8E4M3[128,2304,1152] 339,738,624 B; `w2_weight_scale` U8[128,2304,36] 10,616,832 B. Layer total 1,051,066,368 B ⇒ per expert 8,211,456 B; top-8 = 65,691,648 B.
- Dense per-layer component sizes: local layer attn_dense 53,863,680 B + router 590,336 B + mlp_dense 23,040 B = 54,477,056 B; global layer +328,128 B (dynamic sconv weights) = 54,781,184 B; core layers add controllers 4,718,592 B per layer (read on p=1,2 only) .
- Per-token tiny items not in table: one embedding row 4,608 B (embed tensor itself is 926,318,592 B but is not streamed per token), embed_norm/final norm 4,608 B each, attn_res queries 516,096 B total, cross-pass queries 442,368 B.

## Other checkpoint totals [M]
- `model.llm.*` total 18,889,358,496 B; `model.visual.*` 636,512,256 B; header + data matches 19,526,019,168 B.

## What remains
- Coordinator should change spec/01-model.md table to 2.73 GB dense (or 2.7306), 1.839 GB experts, 0.926 GB unembed full (0.922 GB real-vocab), total 5.496 GB core; optionally note embed is not streamed.
