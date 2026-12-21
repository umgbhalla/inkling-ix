# METAL-PERF2-CODEGEN — G16 ISA disassembly & Metal codegen/tuning research (M4 Max, compile-only)

Date: 2026-12-22. Scope: toolchain/G16 ISA inspection, web/primary-source survey, and Inkling inference
implications. **No GPU runtime execution** (no Metal device/queue/command buffer/GPU probe). Compile-only
and static disassembly only; all commands prefixed with `taskpolicy -b nice -n 19`. Existing files untouched.
Tags: `[M]` measured locally by compile/disassembly (not runtime), `[S]` primary source/third-party report,
`[E]` estimate, `[unverified]` not runtime-verified here.

Artifacts: `probes/metal-undoc/codegen/` (`air/`, `lib/`, `native/`, `logs/`, `build_native.py`,
`simdgroup_gemm_probe.metal`). Repro tools cloned temporarily under `codegen/agx-disassembler/` (deleted after
the run; re-clone `https://github.com/xLPMG/agx-disassembler` to rerun `agx_disasm`).

## 1. Toolchain and G16 ISA visibility `[M]`

Machine/toolchain: Mac16,6 (M4 Max 40c, Apple9, `applegpu_g16s`), macOS 26.5.2, Xcode 26.6,
`Apple metal version 32023.883 (metalfe-32023.883)`, default AIR target `air64_v28-apple-macosx26.0.0` `[M]`.

### What the stock tools do

- `xcrun metal-objdump -d codegen/lib/*.metallib` prints **AIR LLVM IR only**, not G16 machine code.
  `metal-objdump --all-headers` on a `.metallib` fails (`Invalid/Unsupported object file format`);
  `--build-table` takes `=<value>` (help lists `metallib, module, descriptor, object, object-index, pipeline,
  hash, all`); could not get native code through it. `metal-objdump -d` on a native `.native` file also fails:
  `no instruction printer for target agx3---macho` and `'g16s-b0' is not a recognized processor` `[M]`.
- `xcrun metallib` only links AIR into `MTLB` containers (no `applegpu_*` slice) `[M]`.
- `xcrun metal-tt <file.air>` / `applegpu-nt` direct fails: wrapper plugin reports
  `Plugin interface not implemented: AIRNTEmitObject`; `applegpu-nt -arch applegpu_g16s` without
  `-platform_version` also reports AIR version 2.8 > target 2.5. `applegpu-nt -mllvm -help-hidden` exposes
  AGX3 backend knobs (`--agx3-tmp-reg-limit`, `--agx2-set-spill-to-lm-tgt-occupancy-limit`,
  `--agx2-set-spill-to-lm-tgt-spilling-room`, `--agx3-flag-reg-limit`, `-print-after-isel`,
  `-print-after-all`), but the driver still has no working object emitter on this toolchain `[M]`.

### Working native-slice path (via pipeline JSON) `[M]`

`metal-tt` works when given a pipeline-description JSON referencing a `.metallib`, exactly as used by
`xLPMG/agx-disassembler`'s `scripts/cross_compile.py`:

```bash
cd probes/metal-undoc/codegen
# 1) source -> AIR -> metallib
taskpolicy -b nice -n 19 xcrun metal -std=metal4.0 -c ../mpp_gemm_bf16.metal -o air/x.air
taskpolicy -b nice -n 19 xcrun metallib air/x.air -o lib/x.metallib
# 2) pipeline JSON (library path absolute; one entry per compute kernel)
cat > x.mtlp-json <<'JSON'
{"libraries":{"paths":[{"label":"L","path":"/ABS/PATH/lib/x.metallib"}]},
 "pipelines":{"compute_pipelines":[{"compute_function":"alias:L#k"}]}}
JSON
# 3) translate AIR -> native applegpu slice
taskpolicy -b nice -n 19 xcrun metal-tt -macos-version-min 26.5 -arch applegpu_g16s x.mtlp-json -o native/x.native
# 4) disassemble / analyze G16 ISA (re-clone xLPMG/agx-disassembler into codegen/)
PYTHONPATH=agx-disassembler/src python3 -m agx_disasm info  native/x.native
PYTHONPATH=agx-disassembler/src python3 -m agx_disasm disasm --summary --counts native/x.native
PYTHONPATH=agx-disassembler/src python3 -m agx_disasm disasm --cfg --dataflow --stalls native/x.native
PYTHONPATH=agx-disassembler/src python3 -m agx_disasm diff native/a.native native/b.native
```

Output is a real Mach-O 64-bit `applegpu` executable with `__compute` containing `_agc.main`, `__GPU_METADATA`,
`__reflection`, etc. Verified `[M]` on `simple.native` and `sg.native`; `agx-disasm` decodes G16 opcodes
(`device_load`, `device_store`, `mma acc.f32`, `fma/fadd16`, `get_sr`, `icmp`, `while_icmp`, `wait`, ...).
`metal-tt` also accepts `-arch applegpu_g16g/g16p/g15s/...`.

### G16 codegen observations `[M]`

| Kernel | Source / notes | Insts | Text B | GPR / uniform | Spill | Instruction mix / analysis |
|---|---|---:|---:|---:|---:|---|
| `k` (`simple.native`) | `out[tid]=float(tid)*2+1`, MSL4.0 | 5 | 38 | 2 / 4 | 0 B | 1 `f32_alu/ffma32`, `conv/u32_to_f32`, `device_store`, `get_sr`, `stop`; 100% decode; peak_regs=4 |
| `sg_gemm` (`sg.native`) | hand-written 64x64 tile, 4× `simdgroup_float8x8`, half×half→f32, 4 warps | 124 | 1176 | 36 / 16 | 0 B | loop 44 insts with **4 `mma/acc.f32`** (9.1%), 33 int ALU address math, 4 `device_load`, 4 `device_store`; non-loop prologue/epilogue; 100% decode; no barriers; max_in_flight 4 |
| `mpp_static_extents` / `mpp_dynamic_extents` | offline MPP `matmul2d` 32×32×16, static vs dynamic extents | 124 / 124 | 604 / 604 | 55 / 52 | 80 B | **Unlowered**: 0 `mma`, 16 `f16_alu/fadd16`, 59 `mov`, 25 `mov_imm8`; contains unresolved symbol `___tensorops_impl_matmul2d_op_run_dv_f16_dv_f16_dv_f32`. Static and dynamic are byte-identical (diff all 0) — cannot use offline for MPP codegen/perf |
| `mpp_int4_half_half_k32` | offline MPP half×int4b→half | 125 | 594 | 53 / 52 | 80 B | Also unlowered stub; 0 `mma`; unresolved `___tensorops_impl_matmul2d_op_run_dv_f16_dv_i4_dv_f16` |
| `static_tensor_ref` | `tensor<device half, extents<int,16,32>>` + static slice, no MPP | 74 | 464 | 8 / 40 | 0 B | 100% decode, 15 blocks; heavy bounds/guard code: 12 `if_icmp`, 8 `else_icmp`, 10 `icmp`, 7 `jmp_exec_none`, 8 `pop_exec`, 28 sync — static tensor view still emits many validity branches |

Key caveats `[M]`:
- **MPP cannot be codegen-inspected offline on this toolchain.** Any kernel using `cooperative_tensor`
  fails in `applegpu-nt` with `unsupported deferred-static-alloca-size function body ...MTL_SIZEAS`;
  non-cooperative `matmul2d::run` emits an unresolved external stub (`air.externally_defined` symbol), not
  tensor instructions. Confirms xLPMG README: offline `metal-tt` does not invoke host `Metal.framework`
  lowering for `libTensorOps.rtlib`; only runtime compilation lowers MPP `[M]`/`[S]`.
- Function-constant kernels cannot be lowered offline unresolved: `cannot lower module with unresolved
  function constants` (`32_function_constant_mpp`, `34_function_constant_scalar`) `[M]`.
- Native metadata reports `gpr_count`, `uniform_reg_count`, `threadgroup_memory_bytes`, `spill_bytes`,
  `max_total_threads_per_threadgroup`, `has_barrier` (from `__GPU_METADATA` FlatBuffer). Architectural
  register-file size and occupancy formula are not documented (`isa.md` marks unverified) `[unverified]`.
  `--mllvm` has explicit occupancy-limit/spill-to-LM tuning flags, showing the compiler models occupancy and
  LM spilling internally `[M]`.

## 2. Web/primary-source tuning techniques (2025–2026)

Primary links:
- Rigel M4 Max MPP/cooperative-tensor study: https://arxiv.org/abs/2606.12765
- llama.cpp few-row 8×8 simdgroup MMA PR #29869: https://github.com/ggml-org/llama.cpp/pull/29869
- llama.cpp MPP prefill kernel PR #20962 (M5 Max): https://github.com/ggml-org/llama.cpp/pull/20962
- xLPMG AGX3/G16 disassembler + ISA reference: https://github.com/xLPMG/agx-disassembler
- Helion MPP attention/fusion PRs: https://github.com/pytorch/helion/pull/4885 , /4921 , /4922
- lastowl MPP attention M4/M5 notes: https://github.com/lastowl/mtlattn/blob/main/docs/PERFORMANCE.md
- Tungsten MTL4 `matmul2d` on M5: https://tungsten-lang.org/articles/metal4-matmul2d-on-m5-max
- Apple MPP guide, WWDC26 330, MLX NAX `steel/gemm/nax.h`, Apple AI Guide Part 11 `[S]` (as cited in
  `probes/results/METAL-PERF2-WEB.md`; not re-fetched this pass).

Concrete techniques and caveats:
- **MPP on M4 is shader-core lowering, not a tensor accelerator.** Rigel: MPP fp16 ~14.8 TFLOP/s at 2048³,
  only 1.05–1.21× tuned `simdgroup_matrix`; fp8 0.87–0.94× fp16. Cooperative-destination fused bias+GELU:
  **+20.3% @512³, +12.9% @1024³, +6.5% @2048³**; fused attention loses **3.6–9×** at S≤8192 `[S]`.
- **Few-row 8×8 simdgroup MMA is the proven M4/M4-Max-family decode lever.** llama.cpp #29869: M4 Mac mini
  16 GB, Qwen3.5-4B Q4_K_M batched decode 8 streams **36.8→95.3 tok/s (2.59×)**, 4 streams **36.6→64.3**,
  single stream neutral; PR targets M4 (Apple9) before/independent of MPP `[S]`.
- **MPP prefill wins are mostly layout/data-movement, not MPP magic.** #20962 (M5 Max 40c): MPP `kernel_mul_mm`
  split from legacy simdgroup, tile 64×128, B read directly from device (no threadgroup staging), cooperative
  direct stores, geomean **+26.4%** prefill, up to +80.6% DeepSeek-8B-f16, perplexity unchanged `[S]`.
  Applicable idea on M4 only if MPP is used; M4 stock disables Tensor API.
- **Register pressure/barriers matter more than extra fusion.** Helion #4921: keeping row values in
  registers cut barriers 17→6 and threadgroup memory 25→18 KB; #4922 removed redundant MPP barriers 6→3/key
  step (227 vs 233 µs). lastowl: `reduce_rows` blocked by single-SG static_assert for SG=4; cooperative O
  accumulator `[64,128]` fp32 ~**10× slower** (~128 regs/thread collapses occupancy); TM=32 loses occupancy
  via 25 KB vs 12.6 KB threadgroup `[S]`.
- **Static extents/function constants trim bounds checks/branches but have sharp traps.** MLX/llama.cpp use
  function constants for align_M/N/K and mask constants; Apple MPP guide promotes static extents.
  Static slices skip bounds checks and can page-fault on partial edges — use `dynamic_extent` on any partial
  edge; cooperative inputs require single-SG scope, static K, no transpose, and runtime
  `is_compatible_as_*` guard; `requiredThreadsPerThreadgroup` via MTL4Compiler is mandatory for cooperative
  kernels `[S]` (consistent with our `static_tensor_ref` showing heavy guard code `[M]`).
- **Occupancy/threadgroup memory rules:** `threadgroupMemoryLength` must be multiple of 16 B; MPP cooperative
  attention examples trade ~25 KB threadgroup memory for occupancy; metadata exposes register count and spill.
  Exact M4 architectural GPR file size / blocks-per-core occupancy table is not publicly documented
  `[unverified]`; treat `gpr_count`, `spill_bytes`, threadgroup bytes and loop live ranges from `agx-disasm`
  as proxy metrics for A/B compile-only screening `[E]`.
- **Strata kernel tuning / MLX NAX:** MLX `steel/gemm/nax.h` uses `matmul2d_descriptor(16,32,16,...,
  relaxed_precision=true, multiply_accumulate)` with all three cooperative operands and targets M5+;
  MPP NAX is not an M4 advantage. Strata-specific measured M4 results were not verified in this pass
  `[unverified]`.
- **ISA reverse engineering:** `agx-disassembler` is pure Python, AGX3/Apple9 (`g15*/g16*`, includes M4 Max
  `g16s` verified on hardware), supports MPP kernels when compiled at runtime; `dougallj/applegpu` covers
  M1/G13 only; `metal-perf`/`gpucapture`/`gpudebug` (Xcode 27) provide static/line attribution `[S]`.

## 3. Application to Inkling inference on M4 Max

### Decode M=1 / MoE gather (memory-bandwidth bound)
- M=1 GEMV/MoE gather is dominated by weight bytes and gather coalescing; MPP/cooperative tensors add register
  pressure and do not raise effective GEMM throughput at M=1 `[E]`.
- Highest-value codegen levers: (a) batched few-row/multi-stream 8×8 simdgroup MMA only when serving ≥2
  streams or speculative rows (#29869 gives 2.59× at 8 streams; single stream neutral) `[S]`; (b) coalesced
  128-bit/`float4` loads and index math reduction (our `sg_gemm` spends 78/124 insts on int address math,
  only 4 MMA `[M]` — in decode the ratio is even more address/load heavy); (c) keep GPR count low enough to
  avoid LM spill (our 64×64 simdgroup tile uses 36 GPR/16 uniform, 0 spill `[M]`; lastowl shows ~128 regs
  collapses occupancy `[S]`); (d) function constants for MoE group size/top-k/shape to dead-code-eliminate
  loops/branches where shapes are static `[E]`.
- Avoid MPP cooperative fusion for decode kernels `[S/E]`.

### Prefill chunk GEMM
- If Inkling uses an MPP path (host-compiled at runtime, since offline MPP cannot lower), fuse bias/GELU/SiLU
  epilogue into the cooperative destination: measured local +3–15% on real/square shapes `[M]`
  (`METAL-PERF2.md`), Rigel +6.5–12.9% `[S]`; never fuse attention (3.6–9× slower `[S]`).
- If Inkling uses simdgroup MMA (M4 stock path), tile 64×128 or 64×64, avoid threadgroup staging of B when
  direct device loads coalesce, lower GPR/spill pressure, and use static tile shapes with dynamic edge extents
  `[S]`/`[E]`. Do not assume MPP beats simdgroup on M4 (at most ~1.05–1.21× at large GEMM `[S]`).
- Exact mode: keep `#pragma clang fp contract(off)`/precise math policy; bf16 implicit float→bfloat cast
  miscompile workaround still required (explicit RTNE bit ops) `[S]`.

### Ranked experiments (compile-only first unless marked runtime)

| Rank | Experiment | Expected gain | Safety/cost |
|---:|---|---|---|
| 1 | Compile-only `agx-disasm` A/B of Inkling GEMM/GEMV kernels: dynamic vs function-constant/static tile shapes; count branches, instructions, gpr/spill; use same `metal-tt` pipeline JSON path | 2–10% codegen/launch reduction `[E]`; high confidence branch/bounds overhead trims | Compile-only safe; MPP kernels excluded until runtime lowering; keep dynamic edge extents |
| 2 | **Runtime** few-row/streamed 8×8 simdgroup MMA decode kernel A/B (8-stream/4-stream/multi-token verify) vs current GEMV | Up to 2.6× batched decode (#29869), single stream ~0 `[S]` | Runtime GPU lease via `ixprobe`; exactness gate; M4 has no MPP requirement |
| 3 | **Runtime** MPP cooperative epilogue fusion for prefill (bias+activation+residual) if on MPP path; fallback simdgroup | +3–15% measured local prefill epilogue `[M]`; +6.5–12.9% Rigel `[S]` | Runtime; layout query + `requiredThreadsPerThreadgroup` + bf16 cast guards; avoid attention fusion |
| 4 | **Runtime** register/occupancy sweep on attention/MoE kernels: reduce cooperative accumulator / threadgroup memory, keep rows in registers, remove redundant barriers | 2–10% attention/decode `[S]` Helion/lastowl; avoid 10× occupancy collapse | Runtime; A/B interleaved; must validate exact numerics |
| 5 | **Runtime** MoE gather coalescing/unrolling + explicit `float4`/vector loads and fewer index ops (guided by `sg_gemm` 78/124 int-ALU finding) | 3–15% decode MoE gather `[E]` | Runtime; moderate risk; bitwise exactness |
| 6 | **Runtime** MTL4/AIR archive + pipeline caching/prewarm (existing `[M]` cold-start ~162×); offline `metal-tt` native slices can precompute pipeline images for deploy | Startup only, large cold-start win | Compile-time/static safe; runtime cache validation |
| 7 | MPP `int4b`/bf16 quantized matmul on M4 | ~0–1× fp16, correctness hazards (int32 >2^24) `[S]`; local unlowered offline | Low priority; experimental only |

## Bottom line
- Real G16 ISA disassembly is available **without GPU runtime** via `metal-tt` pipeline JSON → `.native`
  + `xLPMG/agx-disassembler`; `metal-objdump`/`metallib` alone only expose AIR. `[M]`
- Offline MPP/cooperative-tensor lowering is not supported on this toolchain; static/dynamic MPP probes
  cannot be analyzed this way. `[M]`
- On M4 Max, MPP is shader-core/compute-layout engineering, not an accelerator; decode gains come from
  few-row simdgroup MMA, coalescing, register/occupancy hygiene, and removing address/guard overhead.
  Prefill gains come from epilogue fusion + tile/data-movement layout + function-constant specialization.
  `[S]/[M]/[E]`
