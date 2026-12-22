# ref: readable CPU reference of Inkling-2-Mini-Base

Purpose: the official weights, run by code short enough to check against spec/refmath.md by eye.
It is slow on purpose. Fast kernels are tested against it, and it dumps real activations for the ideas in spec/18.

| File | Holds |
|---|---|
| ixref/formats.py | number formats: bf16, e4m3, e2m1, NVFP4, MXFP8, safetensors reading |
| ixref/ops.py | model pieces: norm, clip, conv, attention residual, controller, attention, router, expert |
| ixref/model.py | the 48-visit schedule |
| ixref/dflash2.py | the DFlash2 drafter by incoai: 7 draft tokens per call. The RedHatAI drafter has no reference here |
| run.py | loss on a text, next-token check, activation dump |

Tags such as (L15) or (Q2) are equation numbers in spec/refmath.md.

Run: `VECLIB_MAXIMUM_THREADS=2 taskpolicy -b nice -n 19 uv run --with numpy --with tokenizers==0.23.1 ref/run.py MODEL_DIR --text FILE --max-tokens 64 --dump out.npz`

Exactness: every rounding point of refmath is applied (bf16 stores, activation quantisation).
Sums use Accelerate in f32, so their order is not pinned. This is a numerical reference, NOT the bit-level cspec.
No KV cache: it processes one whole text at a time.

## Trace: check vectors for kernels
`--trace FILE.npz` stores every visit as `VV.name` (VV = visit 00..47). All arrays are [tokens, ...].

| Name | Meaning |
|---|---|
| layer | physical layer of this visit |
| partial_in, partial_out | residual stream before and after |
| in_q, in_k, in_v | attention inputs, before their norms |
| q, k, v | after conv and clip; k and v are what a cache stores |
| attn, A | heads' output before wo_ud; attention block output |
| moe_x | after mlp_norm: input of the router and the experts |
| ids, gamma | the 8 chosen experts and their weights |
| moe_out, F | sum of the 8 experts; MoE block output |

Compare with a tolerance, not bit by bit: the sum order here is not pinned.
