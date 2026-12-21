```text
id:         R-METAL-PERF2
level:      L4
module:     ix-hwmodel / ix-metal
status:     closed (research campaign; results + clear gains)
owner:      ix-metal
depends:    R-METAL-UNDOC (complete)
produces:   probes/results/METAL-PERF2.md, METAL-PERF2-WEB.md, METAL-PERF2-STATIC.md, probes/metal-undoc/*
acceptance: clear measured gains/verdicts with [M]/[S] evidence; no kernel panic; ixprobe runs clean
branch:     —
```

# R-METAL-PERF2 — deeper Metal performance research (M4 Max)

Full detail: `probes/results/METAL-PERF2.md` (+ `METAL-PERF2-WEB.md`, `METAL-PERF2-STATIC.md`),
sources `probes/metal-undoc/` (`GOAL-PERF2.md`, `mpp_fusion*`, `math_tax.swift`, `mmap_probe.swift`,
`ring_probe.swift`, `bf16_num_probe.swift`). All runtime probes via `probes/harness/ixprobe` GPU lease;
no kernel panic/GPU reset; lease free.

## Clear measured gains [M]
1. **MPP cooperative-tensor epilogue fusion**: fused matmul+epilogue is bit-exact (maxDiff=0) and removes
   the separate epilogue read/write: (plain+epilogue)/fused = 1.059× (4096³), 1.112× (2048³), 1.170×
   (1024³), 1.145× (2304×1152×2304), 1.115× (512×3072×2304), 1.152× (128×3072×2304), 1.032×
   (64×1152×2304). Fused cost ≈ plain matmul. Matches Rigel [S] +6.5–12.9%.
2. **Metal 4 pipelined ring**: 8-dispatch sync p50 82.0 µs/step vs ring-of-4 28.4 µs/step (2.89× host
   throughput over 200 steps); builds on PERF1 sync gain (classic 142.1 → MTL4 71.0 µs, 2.00×).
3. **Exact-mode op tax table**: fast→precise cost = exp 1.29×, tanh 3.28×, rsqrt 2.29×, log 1.73×,
   sigmoid 1.23×; `metal::precise::tanh` per-op equals global precise cost (30.7 Gelem/s) and cuts max
   ULP 24→2 on grid; selective precision is viable.
4. **Zero-copy mmap weights**: copying 128 MB to shared MTLBuffer = 11.51 ms (11.66 GB/s); `bytesNoCopy`
   avoids copy with equal warm read bandwidth (451.4 vs 445.7 GB/s) and near cold pass (0.71 vs 0.57 ms);
   prefault required (web cold mmap fault trap).
5. **MPP bf16 accumulates fp32**: crafted 2048+255×1 → 2303.0 exact (bf16 accum would lose units).
   Native bf16 is accurate enough for L4; web warns of implicit float→bfloat cast miscompiles [S].

## Additional runtime verification [M]
- **MPP int4b host runtime**: `MTLTensorDataType.int4` works (macOS 26.4+); 128 B padded k-plane stride
  `[1,256]` for N=32; crafted signed low-nibble test returned C[0,0]=16.0 (8×-1 + 24×+1), ruling out
  unsigned/high-nibble → low-nibble-first signed int4 confirmed on M4 Max.

## Interesting/failed
- Attention fusion via cooperative tensor: web reports 3.6–9× loss [S]; not attempted.
- MPP int4b: right-operand-only, low-nibble-first, N%128/K%32 alignment; no native M4 throughput win
  and M4 Pro int8 accumulator >2^24 float-rounding hazard [S]; compile-only verified but not runtime promoted.
- Fences do not order dispatches inside one encoder; independent dispatches overlap ~7× [S]; visibility
  None vs Device safety tradeoff. Function constants/static extents help codegen but static slice on partial
  edge page-faults [S]. G16 disassembly practical with agx-disassembler [S].
- Static deep dive (`METAL-PERF2-STATIC.md`, 40 compile probes): cooperative tensor constraints, chained
  matmul/reduction recipes, `requiredThreadsPerThreadgroup=32N`, int4b host tensor rules/packing gap,
  function constants/static extents AIR effects, local G16 ISA disassembly unavailable.
- Codegen deep dive (`METAL-PERF2-CODEGEN.md`): compile-only G16 ISA path via metal-tt pipeline JSON +
  agx-disassembler `[M]`; offline MPP lowering unavailable; 64×64 simdgroup GEMM 36 GPR/0 spill, 78/124
  address instructions; M4 decode lever = few-row 8×8 simdgroup MMA for batched streams; avoid MPP fusion
  at M=1.
- Memory deep dive (`METAL-PERF2-MEMORY.md`): bytesNoCopy full-range wiring + cold mmap ~2 GB/s [S];
  residency idle-unwire ~1–2 s + heartbeat/sharding; cross-VA coherence trap; no buffer cache hints;
  preallocate/in-place KV; power/clock 1.45–3.8× Low vs High Power; ranked probe recipes.
- Block-code GEMV runtime probe (`METAL-PERF2-BLOCKCODE.md`): codec bit-exact (all patterns w=0,
  explicit mixed spans w=0..8, 6 GEMV shapes), but naive decode GEMV 2.0–3.6× slower than raw
  (77–147 vs 316–515 GB/s effective) → fails pre-registered keep gate, kill as-is; fast-decode
  follow-up P-BLOCK-GEMV with ix-astra.
- Head-screen GPU probe (`METAL-PERF2-HEADSCREEN.md`): 5-bit screen on 471 real positions
  (chat/prose/code): conservative margin + outward rounding, median 5 candidates, p90 149, max
  3926, winner kept 471/471, gather bit-exact; NaN/Inf full-head fallback tested; softcap+temp+
  seeded-Gumbel path 471/471 exact (T=0.7/0.5); fast-packed 5f screen 672us vs baseline 1782us =
  2.65x; pipeline **718 vs 1780us = 2.48x**; final-score pipeline **747 vs 1778us = 2.38x**;
  table 317MB vs 922MB. Integrated runtime `head_screen_cli.swift` + `ref/ixref/head_screen.py`
  with formal outward hnorm; E2E on 471 real positions matches CPU reference greedy 471/471 and
  final T=0.7 471/471, corrupted-table fallback 471/471; batch=16 runtime 386/401ms totals vs
  30.75s CPU reference (~39x this run; 28.6x prior conservative).
- Ix-lean kernel designs (`PERF2-IXLEAN-KERNELS.md`): confirmed blockpack descriptor layout matches
  BlockCode.lean; realistic codec ~2.58–2.59 GB/token (saves ~0.91 GB vs raw); GPU GEMV probe plan
  bitwise identical accumulation order. Head screen: fp16-scale 6-bit copy 0.3745 GB; real ||y||≈250–270
  → 6-bit candidates likely 10³–10⁴; ix-lean's real activations favor **5 bits** (median 2 rows, max
  1047 on 26 positions) as first GPU target; fallback/latency kill criteria specified.
