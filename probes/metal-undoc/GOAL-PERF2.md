# Goal PERF2: deeper undocumented Metal performance research (M4 Max, Inkling inference)

Date: 2026-12-22. Owner: ix-metal. Predecessor: `probes/metal-undoc/GOAL.md` (complete, commit 73bc133).
Requirements:
1. Extend the prior Metal investigation into deeper performance-relevant, poorly documented/untested
   features: MPP cooperative_tensor fusion/chaining, MPP int4b/quantized matmul, deeper Metal 4 host
   submission (barriers/visibility, argument table, parallel encode, pipelined commits), exact-mode
   per-op math cost, bytesNoCopy/mmap zero-copy weights, bf16 numerics, G16 codegen/disassembly.
2. Safety invariants unchanged: static/compile-only first; all GPU runtime only via
   `probes/harness/ixprobe` (one GPU lease, short runs, tiny valid descriptors); no private IOGPU/AGX/ANE
   runtime calls; no sudo/system changes; no kernel panic risk; cleanup scratch.
3. Tag every number [M]/[S]/[E]/[unverified]; compare baseline vs variant interleaved in the same process
   for timing-sensitive claims; promote only reproducible >=5% speedup or clear correctness/capability gain.
4. Deliverables: `probes/results/METAL-PERF2.md` (+ raw `METAL-PERF2-*.txt`, clean ixprobe runs),
   packet card `packets/R-METAL-PERF2.md`, docs note update, comms log, commit/push own files only.
5. Wide research: local static/compile + web/primary-source subagents + local runtime AB probes.

## Candidates
- [ ] MPP cooperative_tensor epilogue fusion / chained matmul / row-column reductions.
- [ ] MPP int4b/uint4b runtime matmul (host MTLTensor int4 descriptor, packing, correctness, speed).
- [ ] Metal 4 decode-step profile: argument-table mutation, parallel encoding, barriers vs no barriers,
      pipelined shared-event ring, classic vs MTL4.
- [ ] Exact-mode op tax: per-op precise vs fast (exp/tanh/sigmoid/rsqrt/log/softmax) and mixed
      `metal::precise::*`/`fast` vs global math options; pragma contract off.
- [ ] bytesNoCopy mmap weights: zero-copy MTLBuffer read bandwidth/cold page-fault vs copied/MTLIO.
- [ ] bf16 numerics (MPP & simdgroup accumulation precision vs fp32 ref).
- [ ] G16 ISA / metal-objdump / applegpu-nt codegen inspection; function constants/static extents.
- [ ] MTL4CounterHeap timing granularity vs legacy; lower priority.
- [ ] MTL4PipelineDataSetSerializer/MTL4Archive runtime (optional; classic archive already 162x).

## Acceptance
At least 3 new measured findings with clear verdicts (gain or no-gain), updated docs + packet card,
pushed to origin/main; no kernel panic; GPU lease free; scratch cleaned.
