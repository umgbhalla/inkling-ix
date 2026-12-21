# Packet board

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
| P-HEAD-MASK | T-WEIGHTS | built | - | ix-perf |
| P-BF16-HIST | T-WEIGHTS | built | - | ix-astra |
| P-EXPERT-HIST | T-WEIGHTS | ready | - | - |
| P-BF16-BLOCK | T-WEIGHTS | ready | - | - |
| P-HEAD-SWEEP | T-WEIGHTS | ready | - | - |
| P-BLOCKPACK | T-WEIGHTS | built | - | ix-astra |
| P-BLOCK-GEMV | T-WEIGHTS | built | - | ix-astra |
| P-FIXED-GEMV | T-WEIGHTS | built | - | ix-astra |
| P-REF-NVFP4 | T-REF | built | - | ix-astra |
| P-REF-BF16 | T-REF | ready | - | - |
| P-HEAD-REDUCE | T-WEIGHTS | ready | - | - |
| P-NVFP4-GEMV | T-WEIGHTS | claimed | - | ix-astra |
