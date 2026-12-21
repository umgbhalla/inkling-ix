# ref: readable CPU reference of Inkling-2-Mini-Base

Purpose: the official weights, run by code short enough to check against spec/refmath.md by eye.
It is slow on purpose. Fast kernels are tested against it, and it dumps real activations for the ideas in spec/18.

| File | Holds |
|---|---|
| ixref/formats.py | number formats: bf16, e4m3, e2m1, NVFP4, MXFP8, safetensors reading |
| ixref/ops.py | model pieces: norm, clip, conv, attention residual, controller, attention, router, expert |
| ixref/model.py | the 48-visit schedule |
| ixref/dflash2.py | the published DFlash2 drafter: 7 draft tokens per call |
| run.py | loss on a text, next-token check, activation dump |

Tags such as (L15) or (Q2) are equation numbers in spec/refmath.md.

Run: `VECLIB_MAXIMUM_THREADS=2 taskpolicy -b nice -n 19 uv run --with numpy --with tokenizers==0.23.1 ref/run.py MODEL_DIR --text FILE --max-tokens 64 --dump out.npz`

Exactness: every rounding point of refmath is applied (bf16 stores, activation quantisation).
Sums use Accelerate in f32, so their order is not pinned. This is a numerical reference, NOT the bit-level cspec.
No KV cache: it processes one whole text at a time.
