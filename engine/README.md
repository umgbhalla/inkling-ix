# engine: Inkling-2-Mini-Base on the M4 Max GPU

Tokens in, tokens out. Official weights, mapped straight into the GPU, all 48 layer visits in one command buffer per token.

| File | Holds |
|---|---|
| Weights.swift | the mapped safetensors file and tensor offsets |
| Engine.swift | the visit schedule: which kernel runs on what, in what order |
| Profile.swift | GPU time per stage |
| main.swift | generate, profile and trace commands |
| kernels/stream.metal | embedding, norms, attention residual, controllers, short convs, residual update |
| kernels/attention.metal | cache write, query, relative bias, the 24 heads |
| kernels/moe.metal | router, activation quantisation, NVFP4 and MXFP8 experts |
| kernels/dense.metal | bf16 matrix-vector product, greedy pick |
| ix.py | text in, text out |
| check.py | engine against the CPU reference in ref/, visit by visit |
| loss.py | loss of the engine and the reference on the same text |

Swapping a kernel: keep its buffers, run check.py, then measure.

Proved so far: the rounding branches in kernels/moe.metal (scaled_e2m1), see lean/spec/IxSpec/QuantE2M1.lean. The rest is tested, not proved.

Not done: ring cache for local layers (memory grows with length), batched prompt, sampling, bit-exact sum order (cspec).
