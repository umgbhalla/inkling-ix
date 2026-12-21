```text
id:         R-METAL-PERF2-CODEGEN
level:      L4
module:     ix-research
status:     closed
owner:      ix-metal subagent (compile-only / static disassembly / web research)
depends:    R-METAL-PERF2-WEB, R-METAL-STATIC
produces:   probes/results/METAL-PERF2-CODEGEN.md + probes/metal-undoc/codegen/
acceptance: G16 ISA/toolchain inspection, tuning survey, Inkling-ranked experiments; no GPU runtime; no existing file edits; no commits
branch:     —
```

# GAP-R-METAL-PERF2-CODEGEN — findings

Status: **closed** (compile-only/static research). Full detail: `probes/results/METAL-PERF2-CODEGEN.md`.
No Metal device/queue/command buffer/GPU work was run. Artifacts under `probes/metal-undoc/codegen/`.

## Key findings

- **G16 ISA is obtainable without GPU runtime** `[M]`: compile `.metal` → AIR (`metal -c`) → `.metallib`
  (`metallib`) → pipeline JSON (`{"libraries":...,"pipelines":{"compute_pipelines":[{"compute_function":"alias:L#kernel"}]}}`)
  → `metal-tt -macos-version-min 26.5 -arch applegpu_g16s x.mtlp-json -o x.native` → disassemble with
  `xLPMG/agx-disassembler` (`PYTHONPATH=agx-disassembler/src python3 -m agx_disasm info|disasm|stats|diff
  x.native`). Output is a real `applegpu` Mach-O with decodable G16 instructions. Direct `metal-tt` on
  `.air`/`.metal` fails (`AIRNTEmitObject` unimplemented; unknown file type); `metal-objdump` on `.metallib`
  only prints AIR LLVM IR and cannot disassemble native G16 (`no instruction printer for target agx3---macho`).
- **Compile-only G16 evidence** `[M]`: simple kernel = 5 insts/38 B, gpr=2, uniform=4, 100% decode.
  Hand-written 64×64 `simdgroup_float8x8` half→f32 GEMM = 124 insts/1176 B, gpr=36, uniform=16, spill=0,
  4 `mma/acc.f32` in a 44-inst loop, 78 int ALU address/control instructions, 4 loads/stores, no barriers.
  Static tensor extents probe generated 74 insts/464 B and heavy bounds/guard branches (12 `if_icmp`,
  8 `else_icmp`, 10 `icmp`, 28 sync) despite static extents — measure per-kernel before assuming extents
  remove all checks.
- **Offline MPP/cooperative-tensor lowering is unavailable** `[M]`: cooperative kernels fail `metal-tt` with
  `unsupported deferred-static-alloca-size function body ...MTL_SIZEAS`; non-cooperative MPP kernels lower to
  unlowered stubs (0 `mma`, 16 placeholder `fadd16`, external `___tensorops_impl_matmul2d_op_run_*`), and
  static vs dynamic MPP probes are byte-identical. Confirms `agx-disassembler` README: offline compilation
  does not run host `Metal.framework`/`libTensorOps.rtlib` lowering. MPP codegen/perf must be measured at
  runtime or via Metal archive captures. Function-constant probes also fail offline (`unresolved function
  constants`).
- **Web/primary-source technique summary** `[S]`: M4 Max MPP is shader-core lowering, 1.05–1.21× tuned
  simdgroup at large GEMM, fp8 0.87–0.94×; cooperative epilogue bias+GELU +6.5–12.9% (Rigel), fused attention
  loses 3.6–9×. Proven M4 decode lever is few-row 8×8 simdgroup MMA (llama.cpp #29869: 8-stream 36.8→95.3
  tok/s = 2.59×, single stream neutral). MPP prefill wins (#20962 M5 Max +26.4% geomean) come from layout /
  direct device B reads / direct stores. Register pressure/barriers dominate fusion gains (Helion #4921/#4922,
  lastowl: cooperative accumulator ~10× slower at ~128 regs/thread). Function constants/static extents trim
  checks but static slices can page-fault on partial edges; cooperative kernels need single-SG scope, static
  K, no transpose, `requiredThreadsPerThreadgroup` + MTL4Compiler path. MLX NAX/steel GEMM targets M5+;
  Strata-specific M4 numbers not verified here `[unverified]`. `dougallj/applegpu` covers M1/G13 only.
- **Inkling implications** `[E]`: decode M=1/MoE gather is bandwidth/address-math bound — prioritize coalesced
  vector loads, index-math/register reduction, low GPR/spill, and few-row simdgroup MMA only for batched
  streams/multi-token; avoid MPP cooperative fusion for M=1. Prefill chunk GEMM benefits from cooperative
  epilogue fusion (bias/activation/residual) on an MPP path (+3–15% local `[M]`, +6.5–12.9% `[S]`), or
  simdgroup tile/layout/occupancy tuning on simdgroup path; never fuse attention. Function constants/static
  tile shapes are good compile-only A/B candidates with `agx-disasm` instruction/branch/gpr/spill diffs.
- **Ranked next experiments**: (1) compile-only `agx-disasm` A/B of Inkling kernels (static/function-constant
  shapes, index math, gpr/spill) — safe; (2) runtime few-row 8×8 simdgroup MMA batched decode A/B; (3)
  runtime MPP cooperative prefill epilogue fusion + layout query + bf16 cast guard; (4) runtime register/
  occupancy/threadgroup/barrier sweep; (5) runtime MoE gather coalescing/unrolling; (6) pipeline cache/prewarm.
  All runtime experiments require `probes/harness/ixprobe` GPU lease, interleaved A/B, exactness gate.
