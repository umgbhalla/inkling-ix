# Packet board

`built` here means finished and merged into main. It does not mean that the engine uses the result. Rows marked `draft` or `ready` with no owner were planned and never claimed. The engine has its own attention kernels.

| Id | Track | Status | Depends | Owner |
|---|---|---|---|---|
| C-STRUCT | contract | ready | — | — |
| C-TENSOR | contract | ready | — | — |
| C-NUM | contract | ready | — | — |
| C-OP | contract | ready | C-NUM, C-STRUCT | — |
| C-VEC | contract | draft | C-OP | — |
| C-PLAN | contract | ready | C-STRUCT | — |
| C-HOOK | contract | ready | C-STRUCT | — |
| C-MANIFEST | contract | ready | — | — |
| C-MACHINE | contract | ready | — | — |
| B2-LLAMACPP | T-BENCH | ready | C-MANIFEST | — |
| B2-MLX | T-BENCH | ready | C-MANIFEST | — |
| PV-DISCOVER | T-PRIV | ready | — | — |
| K-ATTN-DECODE | T-KERN | draft | C-OP, C-NUM | — |
| K-ATTN-PREFILL | T-KERN | draft | C-OP, C-NUM | — |
| K-RELBIAS | T-KERN | draft | C-OP | — |
| L-ATTN | T-LEAN | draft | C-NUM | — |
| P-ATTN-PROBES | T-HW | ready | — | — |
| S-PERFSEARCH | T-SEARCH | draft | C-PLAN, C-MACHINE, ix-bench | — |
| S-SIM-CAL | T-SEARCH | draft | C-MACHINE | — |
| L-CORE | T-LEAN | draft | — | — |
| L-CODEGEN | T-LEAN | draft | L-CORE, C-OP | — |
| L-E2E | T-LEAN | draft | all L-* | — |
| E-EXPERTS | T-MODEL | built | - | ix-astra |
| E-QUANT-NV | T-MODEL | built | - | ix-astra |
| P-SHARED-LEASE | T-HW | built | - | ix-astra |
| E-NVFP4-DOT | T-MODEL | built | - | ix-astra |
| E-LOAD | T-MODEL | built | - | ix-astra |
| P-PROBE-EXIT | T-HW | built | - | ix-astra |
| P-LEASE-WAKE | T-HW | built | - | ix-astra |
| E-LOCAL-KV | T-MODEL | built | - | ix-astra |
| E-CLI | T-MODEL | built | - | ix-astra |
| E-WEIGHTS-LIFE | T-MODEL | built | - | ix-astra |
| P-PROBE-OVERLAP | T-HW | built | - | ix-astra |
| R-BF16-WIDEN | T-REF | built | - | ix-astra |
| P-REF-NVFP4 | T-REF | built | - | ix-astra |
| E-LOSS | T-MODEL | built | - | ix-astra |
| P-LEASE-SET | T-HW | built | - | ix-astra |
| E-KV-BOUNDARIES | T-MODEL | built | - | ix-astra |
| R-BF16-ROUND | T-REF | built | - | ix-astra |
| E-HEAD-ORDER | T-MODEL | built | - | ix-astra |
| P-CHAIN-ORDER | T-HW | built | - | ix-astra |
| P-TILE-CHECK | T-HW | built | - | ix-astra |
| P-CHAIN-RERUN | T-HW | built | - | ix-astra |
| R-BF16-ROWS | T-REF | built | - | ix-astra |
| R-HEAD-MEM | T-REF | built | - | ix-astra |
| P-THIN-STEPS | T-HW | built | - | ix-astra |
| E-THIN-EXPERTS | T-MODEL | built | - | ix-astra |
| P-PROBE-TREE | T-HW | built | - | ix-astra |
| R-HEAD-PACK | T-REF | built | - | ix-astra |
| E-THIN-DENSE | T-MODEL | built | - | ix-astra |
| E-STEP-SCREEN | T-MODEL | built | - | ix-astra |
| P-STEP-COST | T-HW | built | - | ix-astra |
| E-STEP-GRID | T-MODEL | built | - | ix-astra |
| E-STEP-BIND | T-MODEL | built | - | ix-astra |
| E-WEIGHT-KEYS | T-MODEL | built | - | ix-astra |
| E-FULL-STEP | T-MODEL | built | - | ix-astra |
| P-PROMPT-STEPS | T-HW | built | - | ix-astra |
| E-DENSE-MID | T-MODEL | built | - | ix-astra |
| E-PLAN-TILES | T-MODEL | built | - | ix-astra |
| E-PROMPT-IDS | T-MODEL | built | - | ix-astra |
| E-MOE-GRID | T-MODEL | built | - | ix-astra |
| P-ENCODE-CPU | T-HW | built | - | ix-astra |
| E-ATTN-GRID | T-MODEL | built | - | ix-astra |
| E-NORM-GRID | T-MODEL | built | - | ix-astra |
| P-CHUNK-COMPACT | T-HW | built | - | ix-astra |
| R-OFFLINE | T-SEARCH | built | - | ix-astra |
| R-MEGAKERNELS | T-SEARCH | built | - | ix-astra |
| P-HEAD-MASK | T-WEIGHTS | built | - | ix-perf |
| P-BF16-HIST | T-WEIGHTS | built | - | ix-astra |
| P-EXPERT-HIST | T-WEIGHTS | ready | - | - |
| P-BF16-BLOCK | T-WEIGHTS | ready | - | - |
| P-HEAD-SWEEP | T-WEIGHTS | ready | - | - |
| P-BLOCKPACK | T-WEIGHTS | built | - | ix-astra |
| P-BLOCK-GEMV | T-WEIGHTS | built | - | ix-astra |
| P-FIXED-GEMV | T-WEIGHTS | built | - | ix-astra |
| P-ROW-WINDOW | T-WEIGHTS | built | - | ix-astra |
| P-HEAD-WINDOW | T-WEIGHTS | built | P-ROW-WINDOW | ix-astra |
| P-REF-BF16 | T-REF | ready | - | - |
| P-HEAD-REDUCE | T-WEIGHTS | ready | - | - |
| P-NVFP4-GEMV | T-WEIGHTS | built | - | ix-astra |
| E-DENSE | T-MODEL | built | - | ix-astra |
| E-LONG-GRID | T-MODEL | built | E-ATTN-GRID | ix-astra |
| E-RES-GRID | T-MODEL | rejected | E-LONG-GRID | ix-astra |
| P-AIR-GRID | T-HW | built | P-CHUNK-COMPACT | ix-astra |
| E-GATE-OVERLAP | T-MODEL | built | - | ix-astra |
| P-MEGAKERNEL | T-HW | claimed | E-GATE-OVERLAP | ix-metal |
| P-AIR-FMA | T-HW | built | P-AIR-GRID | ix-astra |
