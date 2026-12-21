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

The serial engine keeps separate keys and values for each visit. The
40 local visits [S] each keep up to 1,024 positions [S] in a ring. The
8 global visits [S] keep the full sequence. Only cache addresses wrap.
Time order, relative distances, and the trace format stay the same.

Run the layout check from `engine/` without a model or GPU workload.

~~~sh
mkdir -p build
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Engine.swift tests/kv_layout.swift -o build/kv-layout
build/kv-layout
~~~

Test local rotations and global history against the built Metal library
from the same directory. This uses the GPU without loading the model.

~~~sh
taskpolicy -b nice -n 19 swiftc -O -j 2 tests/kv_ring.swift -o build/kv-ring
../probes/harness/ixprobe kv-ring --lease gpu --repeat 1 -- build/kv-ring build/ix.metallib
~~~

Still open are batched prompts, sampling and bit-exact sum order (cspec).
