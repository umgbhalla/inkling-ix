# Unconfirmed or partly confirmed corrections (backfill 2026-12-21)

Every spec_correction proposed by the readers was confirmed by a verifier and has been applied (see docs/research/BACKFILL.md). This file lists what was NOT applied: details inside those corrections that verifiers could not confirm or found wrong, reader claims judged wrong or unsupported that would otherwise have changed the spec, and conflicts with measurements written to spec/05 by another agent during this run.

## Details not applied (unconfirmed)

| Target | Claim | Verifier verdict | Source |
|---|---|---|---|
| spec/13 GAP-COM-06 | Unsloth "1.9×" breakdown: B200 1.63×, RTX PRO 6000 1.54×, gfx1151 1.87× | breakdown not found on the docs page; only "users see 1.2-1.3×" confirmed | https://unsloth.ai/docs/models/inkling-2-mini.md ; https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/discussions/20 |
| spec/refmath.md Q2 | per-token activation outer scale and per-16 E4M3 scale details per cfc87 | cfc87 detail not checked; TML primary claims applied instead | https://cfc87.github.io/blog/end-to-end-nvfp4-inkling-2-mini/ |
| spec/refmath.md Q1 | Inkling-2-Small byte study (1,589,011 vectors, 0 mismatches) as evidence for Mini/Base | confirmed for Small only; applied as [unverified, Small] | https://huggingface.co/thinkingmachines/Inkling-2-Small/discussions/9 |
| spec/05 / spec/13 GAP-GPU-12 | 81% read as "the wired cap" | the 81% is the Metal working-set budget; IOGPU wired cap still unmeasured | /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt |
| spec/13 GAP-COM-03 | "68.8 tok/s uses the instruct draft head" | wrong detail: DFlash 2 is a separate 495M Q4 block-diffusion drafter; applied with that fix | https://huggingface.co/blog/alexpospekhov/inkling-2-mini-apple-silicon |
| spec/13 GAP-COM-02 | Base vs Instruct config differ in is_varloop | wrong: both is_varloop:false; differences are eos, model_max_length, mtp_config | config.json of both repos |
| spec/13 GAP-MOD-09 | aurick "natively trained in NVFP4" cited to ggml-org GGUF #3 | wrong citation: it is in Inkling-2-Mini discussion #4 | https://huggingface.co/thinkingmachines/Inkling-2-Mini/discussions/4 |
| spec/13 GAP-VER-03 | TorchLean depends on "FloatLib 4.5.0"; FloatLib README states cast_add_cast/cast_mul_cast; Hesper has RoPE/RMSNorm WIP axioms | wrong / not found: TorchLean requires FloatLib @main (rev 1f57cff); theorems and axioms not located | https://github.com/lean-dojo/TorchLean ; https://github.com/lean-dojo/FloatLib |
| spec/13 GAP-ANE-04 | Bryngelson HAL 0x1b8 = 2 MiB on M4 | 0x1b8 = 2 MB is Bryngelson's M1 value; the 2 MiB M4/M6 figure is 751K's | https://arxiv.org/abs/2606.22283 §21.1 ; 751K §2.1 |

## Reader findings judged wrong or unsupported (not applied anywhere)

| Family:item | Claim | Verdict | Why |
|---|---|---|---|
| llamacpp-issues:GAP-COM-03 | "No mainline M4 Max numbers exist in any thread" | wrong | #32808 has M4 Max 36GB on master 51831d4, UD-IQ3_XXS tg ~24-27 |
| llamacpp-issues:trap #33369 | "4-11 GB to CPU, 5-13×, supports_op rejected scaled MUL_MAT_ID" | unsupported | thread shows 6.2 GiB, pp ~5× slower |
| llamacpp-issues:trap #31472 | "#23268 near-tie replay loops forever" | unsupported | #23268 is a draft-loop timeout |
| llamacpp-prs:GAP-COM-01 | read 85 PRs | unsupported (count unverifiable) | — |
| llamacpp-prs:trap #33186 | tau-on-CPU cost 12-23% on GB10 | wrong | reported gains +22.9% / +26.1% |
| llamacpp-prs:GAP-COM-03 | "M5 Pro tg 3.95 at 32K", "42-45 tok/s at 64K patched" | not located | 64K patched figure seen: 26.5 |
| vllm:GAP-SPD-02 | acceptance "~3.55" in #69081; "draft KV must stay bf16" (#70940) | wrong | #69081: 3.44 GSM8K / 2.84 chat; #70940 adds opt-in FP8 draft cache |
| sglang:GAP-MOD-05 | "decode epilogue fuses MLP conv + residual" (#55904/#58371) | wrong | fusion is in extend/prefill epilogue; decode unchanged |
| mac-ports:trap conv-state trim | MLX reuses prefix only for appended turns | unsupported | statement not found in #2086 |
| mac-ports:trap NVFP4 factor | MLX fallback divides global_scale/2688 in bf16 | unsupported | not found in mlx ops.cpp |
| mac-ports:trap llama.cpp KV | ~146 KB/token = per-slot overhead; 26.6 GB at ub 2048/64k | unsupported | 4 slots share a pool; 26.6 GB not found |
| mac-ports:GAP-COM-03 | "MacInfer keeps f32 activations" | doubtful | ADR-066: 16-bit expert inputs on GPU |
| hf-discussions:GAP-COM-06 | all 189 threads read | unsupported (not checked) | — |
| hf-discussions:trap SWA alloc | M5 Max "~146 KB/token" in the rflx blog | unsupported detail | not in that blog |
| unsloth-ggml:GAP-PERF-03 | "16.6 MiB per 1K q8_0 = exactly refmath 32 KiB/token"; "130 MiB SWA" | unsupported | not located; 17,408 B × 1024 = 17.0 MiB |
| gpu-cpu-hw:trap Metal 4 untracked | MTL4 CBs do not retain resources | unsupported | Apple doc not opened by verifier |
| papers-community:trap lossless SD | 2601.11580 Table 1 shows greedy shifts with batch size | unsupported | not located (mechanism confirmed via vLLM #70267) |
| papers-community:GAP-SPD-01 | rustling "3 of 21 in an agent turn" | not located | — |
| papers-community:GAP-SPD-04 | 0.264 ms per expert | not located | — |

## Conflicts with measurements another agent wrote into spec/05 during this run (not verified by this pipeline)

spec/05-hwmodel-search.md was rewritten concurrently with [M] rows from probes/results/*.md. These conflict with reader [S]/[E] findings and should be resolved by re-running the probes on a quiet machine:

| Topic | Reader finding | spec/05 [M] row |
|---|---|---|
| fp32 denormals | Feature Set Tables list fp32 denormals only for Apple11 → may flush (MSL §8.1) | "fp32 denormals preserved" |
| FMA contraction | safe mode sets contract on (MSL §1.6.3) | "mul+add contracts to FMA 1024/1024 for safe/relaxed/fast" (consistent; -ffp-contract=off untested there) |
| bf16 MMA | simdgroup_bfloat8x8 exists since MSL 3.1 (GAP-GPU-03 [S]) | "bf16 has no MSL type on M4 (must emulate)" |
| SME units | [E] 3 units (2 P + 1 E) | "2 units (one per P cluster)" (P units only; consistent if E unit ignored) |
| MPP peak | Rigel 14.8 TFLOP/s fp16 at 2048³ | 13.93 TFLOPS at 1024³; simdgroup 14.98 |
| GPU watchdog | no published number | no kill up to 63.6 s display asleep / 18 s display on [lower bound] |
| tanh accuracy | precise tanh ≤5 ulp (MSL) | tanh ≤403 ULP measured (mode not stated) |
