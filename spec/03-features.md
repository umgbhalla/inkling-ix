# 03. Features

Each feature: id, behaviour, ladder level, acceptance check. Priority P0 (needed for first correct run) → P3.

## Correctness core
| Id | Feature | Behaviour | Level | Acceptance |
|---|---|---|---|---|
| F-REF | Readable CPU reference (X64, C) | Layer-streamed forward for any token sequence | — | X64 vs external baselines within measured band; C vs X64 band reported |
| F-CSPEC | Single numerics spec | ops.toml → Rust + MSL | L1 basis | Exhaustive bitwise Rust == MSL |
| F-WEIGHTS | Zero-copy weights + repack | mmap, validate, 16 KB aligned pack, per-tensor sha256 | L0 | Hash round-trip; decode tables exhaustive |
| F-TOK | Tokenizer | BPE parity | — | 10K docs identical ids |

## Speed core (all exact mode, L0/L1)
| Id | Feature | Behaviour | Acceptance |
|---|---|---|---|
| F-DEQ | Fused FP4/FP8 dequant GEMV | Unpack in-register, multiply bf16 activations | Bitwise vs ix-ref C |
| F-MOE | Fused MoE decode | router → top-8 → gather experts → combine, one pass over expert bytes | Bitwise; bytes read = model |
| F-ATT-L | Local attention on rings | SWA 1024 + rel bias + sink + gate fused | Bitwise; theorem A1/A2 |
| F-ATT-G | Global attention, paged, split over GPU groups | Chunk-partial softmax with fixed 256-key chunks | Bitwise; A1 |
| F-FUSE | Visit-level fusion | Minimise barriers per visit | Bit-neutral (R2) |
| F-GRAPH | Pre-recorded decode graph | Record 48-visit command sequence once, replay per token | Same bits as un-recorded |
| F-SAMP | GPU sampler | Fused softcap + temperature + top-k/p/min-p over the 200058 real ids (rows may be stored at stride 201024; ids 200058..201023 masked to -inf and never emitted), seeded [S vLLM configs.py:69-71 @8cd19a63; https://github.com/vllm-project/vllm/issues/75376; https://github.com/huggingface/transformers/issues/51605] | Distribution test + bitwise replay |
| F-PREFILL | Chunked prefill | Chunk size from planner | prefill == decode bitwise (or documented ladder) |
| F-BATCH | Batch twins M=2..8 | Same reduction trees as M=1 | Batch-invariant bits (R2) |
| F-PREFIX | Prefix cache RAM + SSD | Radix tree keyed by tokens; stores KV + conv + loop state | Hit == recompute bitwise. Preconditions, each with its own test: (a) every kernel is row-count invariant; (b) conv-state reads for a hit never alias writes in the same launch [S https://github.com/vllm-project/vllm/issues/70266 ; https://github.com/vllm-project/vllm/issues/70043 ; fix https://github.com/vllm-project/vllm/pull/70473] |
| F-LONG | 512K context | Paged global KV, SSD tier optional | Completes; resumable |

## Lossy (FAST mode only, L4)
| Id | Feature | Acceptance |
|---|---|---|
| X-KV8 | FP8 global KV | KL, top-1, PPL, evals within user budget |
| X-INT8 | int8 dense weights | same |
| X-INT4 | 4-bit dense weights | same |
| X-SHARE | Shared KV across passes (Base not trained for it) | same; reported separately |
| X-PASS | 1 or 2 loop passes | same; Base not trained for it |

## Distribution-exact (L2)
| Id | Feature | Acceptance |
|---|---|---|
| F-SPEC | Speculative decoding, rejection sampling | Lean theorem; empirical distribution test; speed ≥ 1.15× where enabled else auto-off |
| F-DRAFT-NGRAM | n-gram / suffix drafter (0 weights) | acceptance rate measured per workload |
| F-DRAFT-SELF | Fewer-pass self-draft | acceptance measured; draft state isolated |
| F-DRAFT-HEAD | Instruct DSpark head reused, or own head trained on Base hidden states | acceptance measured |

## Planner and search
| Id | Feature | Acceptance |
|---|---|---|
| F-PLAN | Length-aware plan selection (L_in, L_out, batch, cache hit) | Chosen plan within 10% of grid-best |
| F-REPLAN | Re-plan as context grows | Switch is bit-neutral in exact mode |
| F-SEARCH | Joint hardware × model knob search | Pareto table; cost model ±10% |
| F-TUNE | Autotune tile sizes per kernel per M | tune.db keyed to machine fingerprint |

## Interp and debug
| Id | Feature | Acceptance |
|---|---|---|
| F-SITES | Every computed value named | Site table covers refmath |
| F-CAPTURE | Capture any site set to SSD | Identity-hook run bitwise == no-hook run (H1) |
| F-PATCH | Set / add / ablate / patch-from-run / SAE splice | Lean H2–H4; cone patching == full rerun (H5) |
| F-LENS | Logit, tuned, coda lens per visit; Jacobian lens (J-lens) needed to reproduce Goodfire Fig 9, which compares four lenses [S https://www.goodfire.com/research/interpreting-inkling-2-mini Fig 9, fn 3] | Reproduces Goodfire figures on Base |
| F-DECOMP | Goodfire decomposition x′ = Σ c_w + c_ρ | D4 proved over ℝ; s_ρ measured per figure |
| F-MON | Always-on monitor plan | Overhead measured; bounded memory |
| F-REPLAY | Bitwise replay of any run | Manifest + seed → identical tokens and captures |
| F-TRACE | Perfetto trace per run | Every kernel + CPU stage visible |

## Hardware
| Id | Feature | Acceptance |
|---|---|---|
| F-PROBE | Probe suite → machine.json | Repeatable within 3% |
| F-THERM | Thermal-aware defaults | Sustained 10-min numbers reported |
| F-FINGER | Boot fingerprint (Mac, macOS build, Metal compiler) | Mismatch → refuse bit-exact claims, re-tune |
| F-PRIV | Private-API experiments | spec/08; quarantined |
