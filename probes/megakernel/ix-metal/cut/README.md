# ix-metal cut probes: fold gate into windowed_wo; fuse NVFP4 w2 + epilogue

Built from `probes/flame/cut` with reviewer fixes from `probes/flame/DESIGNS.md`.
Engine sources are read-only; this folder only builds disposable copies.

Variants (`Cut.on` names in `variants.py`):

- `gate-wo`: late `gate_attn` row_gemv uses round==2 and stores
  `sigmoid(bf(total))` in `gate`; `windowed_wo_gated` multiplies each `attn` value by
  it with `bf`, using two lanes of each SIMD group and `simd_shuffle_xor(v,16)` for
  both packed and raw rows. Removes `apply_gate` and its barrier on the plain
  `onVisit == nil` path; trace/onVisit path keeps the old schedule.
- `w2-end`: `expert_nvfp4_end`, 576 groups x 256 threads, one SIMD group per slot,
  folds the 8 chains per row, sums the 8 slots with eight unconditional
  `simd_shuffle` calls, then runs the unchanged epilogue for channel `group*4+r`.
  Replaces NVFP4 w2 + barrier + epilogue for active.count==1, owners==nil; MXFP8
  and other paths keep the old kernels.

Build:

    taskpolicy -b nice -n 19 bash probes/megakernel/ix-metal/cut/build.sh

Run checks (GPU coordinator, pair mode; position 25 = 26-token ids file):

    IX_LIB=probes/megakernel/ix-metal/cut/build/ix.metallib \
      probes/megakernel/ix-metal/cut/build/cut \
      ~/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors \
      (scratch) \
      1 pair 40 0 1 gate-wo

    IX_LIB=probes/megakernel/ix-metal/cut/build/ix.metallib \
      probes/megakernel/ix-metal/cut/build/cut \
      ~/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors \
      (scratch) \
      1 pair 40 0 1 w2-end

Preregistered kill: any byte difference, or AB_saved or BA_saved median under 0.02 ms
per token, in 2 clean runs at position 25.

Hashes at build:
- `build/cut` `d845da82d4e73ee6e548a266fc27adef10721508d1a0615b58c4c60e47ef66c9`
- `build/ix.metallib` `4a07175c78dc48faab60a44b34ad214582b9be9dc552ce2c7a61abab64756b38`
- `build/Engine.swift` `e99e0b9703ebc735fee696f27426705248fec6ea101950f610008784b45d6f49`
- `variants.py` `5390b3474fd6bdd28f1d6774d0692193e8360017ee277197f6f538a86e3d8f6f`
- `kernel_variants.py` `5a96f4fbb87e2c1d1555150d76d9b64cd61e4be10cb729bd4d0056e10d85eeb5`
