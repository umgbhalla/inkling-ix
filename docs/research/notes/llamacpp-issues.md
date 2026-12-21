# llama.cpp issues (and the Inkling PRs they point at) — reading notes

Source family: ggml-org/llama.cpp GitHub issues, plus the PR bodies those issues cite.
Reader: research subagent, 2026-12-21. Read-only. All quotes and numbers are from the linked threads.
Tags: [S] primary source read (link given) · [E] estimate · [unverified] someone else's claim I did not check · [M] measured here (none: no benchmarks were run, per rules).
Raw dumps (bodies plus comments, JSON): /private/tmp/claude-501/s/418748911588/scratchpad/llamacpp-issues/{i,p}/

## 0. Search coverage

- `gh search issues --repo ggml-org/llama.cpp <q> --limit 300` for q in: inkling (63), inkling2 (33), inkling2_loop (24), DSpark (70), Inkling-2 (61), "Inkling 2 Mini" (57). PRs: inkling (166), DSpark (135). No query hit the 300 cap. The index's "50, hit limit" is out of date: the union has **66 issues** that mention Inkling (one, #2, is a false positive).
- I read the body and every comment of all 65 relevant issues, using `gh issue view --json body,comments`. Long logs were skimmed.
- PR bodies read (body only, not review comments): #32217 #32218 #32429 #32657 #32669 #32694 #32695 #32704 #32740 #32752 #32777 #32799 #32807 #32808 #32825 #32855 #32883 #32940 #32947 #32948 #33034 #33053 #33058 #33060 #33062 #33063 #33073 #33130 #33186 #33256 #33504 #33507 #33564 #33595 #33726 #33773 #33925 #33975 #34098 #34150 #34401 #34412 #34883 #34891 #35177 #35255. Also issues #25618 and #31472, which are generic DSpark ones.
- I did not read: the other ~120 Inkling PR bodies (titles only), any PR review threads, the llama.cpp Discussions (e.g. #32180), the Unsloth fork, or GodGMN's inkling-rdna3 branch.
- **No thread uses the Base checkpoint.** Every report runs instruct Inkling-2-Mini GGUFs (ggml-org IQ4_NL/Q8_0, unsloth UD-*, GSQ-RCO, Uncensored fine-tunes) or TML-d24-varloop-research. rg "Inkling-2-Mini-Base" over all dumps returns 0 hits [S].

## 1. How llama.cpp models the loop (facts relevant to our design)

- Architecture name `inkling2_loop`. GGUF keys are `loop.start=6, loop.end=18, loop.count=3, loop.gate_rank=64` (issues #32710 and #32732 [S]). The 24 physical layers are expanded at load into 48 "cache slots": 0..23 are physical, and **24..47 are passes 2-3 of core layers 6..17, aliasing their weights**. A slot is mapped to its weights by `layer_phys()` (#33040, #33058, #34081 [S]).
- Each slot has its own KV and its own recurrent (short-conv) state. Weights are shared between the slots of one physical layer *after the scale pass*. #32704 [S]: before that fix, passes 2-3 ran the NVFP4 experts **without per-expert scales**, and PPL was 130.43 instead of 7.6531.
- Unsloth's "root" GGUFs used a different layout (block_count=48 with 24 tensors present), which fails with `blk.24.attn_q.weight not found`. Mainline needs the `Mainline_Support/` files, which unsloth says are "same tensors ... byte for byte; only metadata and tensor names differ" (#32817, #32826 [S]).
- Depth mix ("attention residuals", `mix()`): the states are the normalized block bank. K = number of states is small and often odd ("3, then 11/12/13, ...") (#32732 [S]). It runs 120 times per decode token (#33060 [S]). Loop controller `control()` runs 96 times per token, short conv 192, L2 clip 144, SiTU activation 48 (#33060 [S]).
- Global (full-attention) layers carry 3 attn-res queries (one each for the q/k/v streams). SWA layers carry 1, shape {n_embd,1} (#35177 [S]). This matches refmath AR:55-65.
- Only the full-attention K/V convs have input-dependent taps ("the input-dependent taps of the full-attention K/V convs", #33060 [S]). This matches refmath L7/L8.
- Q/K/R clip: `x*min(1,t/|x|) = t*x/max(|x|,t)`. The old graph added 1e-6 to the norm before dividing, so outputs differ only for rows with norm within 1e-6 of t (#32940 [S]).
- Relative-position bias: per layer, a weight matrix with 16 values per row, padded with one zero row, times Rcur (16 per head and token), minus one sink per head and token (#33726 [S]). The index tensor is n_kv x n_tokens I32 and is built from positions with sub/leaky_relu/clamp; it is exact as long as positions < 2^24 (#34891 [S]). The host-built version costs about 20 ms of host work and a 67 MB upload per 512-token ubatch at 32k [S].
- Vocab: `vocab_size=201024` (padded), `vocab_size_unpadded=200058`, `tokenizer.ggml.tokens=200058`. The loader requires tokenizer size == unpadded (#33091 [S]). The padded lm_head plus a `ggml_cont` copy wastes 391 MiB at ub=512 (#34150 [S]).
- Tokenizer: the official tokenizer.json has `ignore_merges: true`. 337 vocab entries cannot be built by merges; e.g. "kwargs" splits into kwar·g·s when the flag is off. Fixed by #32799 together with ggml-org/vocabs test data (#32798, #32799 [S]).
- Fixed loop gates (#33773, open [S]): an optional `blk.N.loop_gate_fixed` replaces each cross-pass controller with `a*cur + b*message` (per-channel a, b fitted in closed form to the controller outputs, no training). Gate weights go from 108 MiB to 1.69 MiB. Decode is +10% on an M3 Max (32.20 to 35.52 tg128) and +2% on a 3090. It is a different model (lossy) — ladder level: not exact.
- Cross-pass KV sharing `loop_share_cache` (#32768 [S]): vLLM/SGLang gate it to varloop and reject it for fixed-loop Mini. It halves global KV (8 to 4 streams; f16 at 512k drops from 16.16 to 8.16 GiB, SWA included). Pitfalls listed: a pass p+1 overwrite racing a pass p read, and prefill vs decode semantic divergence (inside a chunk, tokens attend to pass p, not pass 3).

## 2. Issue-by-issue notes

Format: link · state · what it says · root cause (as established in thread) · tags.

### Correctness / numerics
- https://github.com/ggml-org/llama.cpp/issues/32710 · open · CUDA perplexity NaN with `-ncmoe` / `-ngl 0` and large batches. Working configs give 5.34/6.57/6.02/6.59 (CUDA) and 5.34/6.56/6.05/6.63 (CPU) on 4 chunks of c=512 wikitext; 40 chunks: PPL 6.7620±0.166 [S]. Commenters narrowed the trigger to op-offload of host-resident experts with ubatch ≥32, and only for **loop-layer** experts on the host. `--no-op-offload` or `-ub 16` fixes it [S]. Fixed for that class by #32807.
- https://github.com/ggml-org/llama.cpp/issues/32755 · closed · `--n-cpu-moe` with long prompts gives "GGGG…" garbage. It happens only when loop-layer (6-17) experts are on the CPU; the same bytes from non-loop layers are fine. Verified fixed by #32807 ("copy all experts of a host weight shared by several nodes") [S]. Also reported: a livelock with the MoE cache plus 24 CPU-expert layers, ignoring SIGTERM [unverified].
- https://github.com/ggml-org/llama.cpp/issues/32778 · open · Prompts ≥97 tokens give all-'?' output, and the slot's cached prefix stays corrupt until restart. The reporter speculates 96 = 6x16 [unverified, likely wrong]. The second commenter ties it to the op-offload class (#32710): `--no-op-offload` fixes it, and so does `-ub 16` [S]. The reporter claims it also fails at `-ngl 0` on a CUDA build, but op-offload still sends large batches to the GPU at -ngl 0 (#32710 comment), so this is consistent [S]. Lesson: **a corrupt prefix KV/conv state persists through prefix caching**.
- https://github.com/ggml-org/llama.cpp/issues/32789 · closed · HIP gfx942: every NVFP4 matmul is wrong because the UE4M3 block scales are halved twice (fnuz reinterpret already halves, then an extra /2). Wikitext c512 16 chunks: CPU PPL 8.1853 for UD-Q8_K_XL vs 177.95 broken [S]. 126/128 scale bytes decoded wrong [S].
- https://github.com/ggml-org/llama.cpp/issues/32798 · closed · `ignore_merges` missing (see §1). Fixed by #32799 [S].
- https://github.com/ggml-org/llama.cpp/issues/32804 · closed · CUDA `GGML_ASSERT(s2 <= uint32 max)` in binbcast at ~79k+ context with ub=2048: a 32-bit index overflow in a broadcast op whose size grows with KV extent (the dense bias path) [S].
- https://github.com/ggml-org/llama.cpp/issues/33150 · open · HIP with -np 2: about 1/3 of responses degenerate into a repeated token. Not isolated [S].
- https://github.com/ggml-org/llama.cpp/issues/33424 · closed · CUDA decode -10% because the short-conv fusion stopped matching when `past` aliases the state cell (in-place recurrent state since #30139). Fixed by #33504: the kernel reads the K-1 past values into registers before writing, so an exact alias is safe when one thread runs the whole sequence [S].
- https://github.com/ggml-org/llama.cpp/issues/34369 · closed · A ~10% decode regression from an allocator change (#34030): the loop-controller fusion stopped firing and decode fell back to ~300k extra launches over 316 tokens. Fixed by #33925/#34098. b13190 RTX 3090 decode 91 t/s [S].
- https://github.com/ggml-org/llama.cpp/issues/31828 (Arc B580 comment) · Vulkan blank content on Inkling at temp 1 [S, generic Vulkan Arc bug].
- https://github.com/ggml-org/llama.cpp/issues/33480 · Turing illegal instruction; Inkling is listed among several models; not Inkling-specific [S].
- https://github.com/ggml-org/llama.cpp/issues/25618 and https://github.com/ggml-org/llama.cpp/issues/31472 · open · Greedy speculative output (dspark/dflash/mtp) diverges from vanilla greedy, even at 100% acceptance. Root cause localized for one case: batch-shape-dependent kernel dispatch (`ggml-cpu/repack.cpp` uses gemm iff nrows > 3), so verify-batch logits differ from single-token logits [S]. Measured on CPU MoE models: 11/192 greedy flips between width 4 and width 1 [S].

### Memory / placement (looped-model specific)
- https://github.com/ggml-org/llama.cpp/issues/32910 · closed · A ~7.1-7.8 GB CUDA0 compute buffer regardless of -ngl. Root cause (#32910 comment, fixed by #33256): the scheduler cached one device copy per host weight, so the 3 passes of each loop layer kept 12 x 587 MiB = 7,046 MiB alive at once. Per-split copies bring this down to about 365 MiB [S]. The fix shipped in b13145.
- https://github.com/ggml-org/llama.cpp/issues/32744 · closed · The MoE cache stored loop-layer experts 3 times: 28,188 MiB "host experts" vs a 15,535 MiB host buffer. Dedup gives +48-65% tok/s with bit-identical logprobs (L4: 19.2 to 28.4 IQ4_NL). Fixed by #33130 [S].
- https://github.com/ggml-org/llama.cpp/issues/32718, https://github.com/ggml-org/llama.cpp/issues/32785, https://github.com/ggml-org/llama.cpp/issues/33040, https://github.com/ggml-org/llama.cpp/issues/33499 · open · The layer split runs over the 48 slots, so pass 2-3 KV/conv state lands on a different GPU from the weights. Results: 265-483 graph splits, decode 2-10x slower, OOM on the first device, and a 25 GB compute buffer on Vulkan. Co-locating slots with weights gives splits 265 to 17 (or 7) and decode +32-115% with greedy byte-identical output [S]. A 4x3090 split `6,43,0,0` vs `1,1,1,1` gives splits 483 to 3 and tg 4.14 to 45.35 [S]. Fixes in flight: #33058, #34412 (open), #33198 (closed).
- https://github.com/ggml-org/llama.cpp/issues/32757 · closed · SYCL had no indexed-bias FA, so all 48 FA nodes ran on CPU. The dense bias path needs a 2772 MiB compute buffer at ctx 8192/ub 1024 vs 315 MiB with FA, and fails at 105k [S]. Fixed by #34061.
- https://github.com/ggml-org/llama.cpp/issues/33270 · open · Vulkan RDNA4 decode uses ~25% of bandwidth: about 576 small MUL_MAT_ID dispatches per token (~1.4 MB each), so it is latency/occupancy-bound [S/E]. The comment says the attention compute buffer grows with ubatch: ub 32 instead of 512 lets 1M context fit on 16 GB [S].
- https://github.com/ggml-org/llama.cpp/issues/33325 · closed · Vulkan `prompt_save` assert "tensor not allocated" on the second request, only at -c 1048576 [S].
- https://github.com/ggml-org/llama.cpp/issues/33326, https://github.com/ggml-org/llama.cpp/issues/33369, https://github.com/ggml-org/llama.cpp/issues/33263, https://github.com/ggml-org/llama.cpp/issues/33401 · Vulkan kept NVFP4/scaled experts on the CPU (the MUL_MAT_ID shared-memory limit with the UE4M3 LUT; and a regression in #28898 because scaled MUL_MAT_ID was unsupported). Strix Halo pp512 38.7 to 507, tg 5.9 to 29.5 after #29791 [S]. Lesson: **one unsupported dtype/op silently moves 4-11 GB of weights to the CPU** while the log still says "offloaded 49/49".
- https://github.com/ggml-org/llama.cpp/issues/33132 · closed · `cudaGetDeviceProperties` was called per cross-device input (0.7-1.9 ms each on CUDA 12.x); 2.54 to 20.7 t/s [S]. Generic.
- https://github.com/ggml-org/llama.cpp/issues/33228 · open · Vulkan TOP_K on the second logits row asserts: 200058*4 = 800232 B, which is only 8-byte aligned (800232 mod 64 = 40) [S]. Lesson: **unpadded vocab row strides break alignment**.
- https://github.com/ggml-org/llama.cpp/issues/33101 · closed · MoE-cache assert `sel->op == GGML_OP_RESHAPE`. Fixed by #33133 [S].

### Performance profiles
- https://github.com/ggml-org/llama.cpp/issues/32846 · open · T4 prefill nsys: **21.5% in the depth-mix block-bank chain** (concat, rms_norm, repeat, matmul, softmax, transpose/cont, matmul, as `get_rows_float_vec`), ~35% MMQ, 3.4% FA [S]. Cites Unsloth's `depth_mix_f32` (source unpublished; R9700 873-1010 vs 267 tok/s prefill) and GodGMN's public `inkling-rdna3` fusions: pp4096 854 to 1802, PPL 5.9465 vs 5.9472 [unverified].
- https://github.com/ggml-org/llama.cpp/issues/32707 · open · 5090 prefill ~200 t/s early on (dense-bias era) [S].
- https://github.com/ggml-org/llama.cpp/issues/30832 (comment by kbertalan) · RDNA2 Vulkan scalar FA: the 8 full-context FA calls per ubatch dominate prefill and grow superlinearly (819 ms per call at 20k KV). SWA calls are flat ("KV capped at 1536" at ub 512) [S].
- https://github.com/ggml-org/llama.cpp/issues/33444 · open · Hexagon NPU: 89.8% of NPU time is in short-K float MUL_MATs (K=2-5 depth mix, K=16 rel-pos). The NPU is 7.6x slower than CPU [S]. Lesson: **the short-K matmuls in this model kill generic GEMM backends**.
- https://github.com/ggml-org/llama.cpp/issues/34604 · Pascal CUDA vs Vulkan: Inkling Q3_K_XL 8.80 vs 13.32 tg [S].
- https://github.com/ggml-org/llama.cpp/issues/33005 · Xe3 Vulkan FA decode occupancy: the Inkling shape (8 KV heads, 24-head mask) at kv 32k takes 4262 us per call with 2 WG/core vs 617 us with 48 WG/core [S]. Lesson: **split-KV parallelism matters at decode**.
- https://github.com/ggml-org/llama.cpp/issues/33091 (comment) · On a CPU-only 48 vCPU Xeon, 16.5 GB Q4_K and 8.95 GB IQ2_XS both decode at 13.1-13.2 t/s, "signature of a latency-bound looped MoE" [unverified interpretation].

### Speculative decoding (not applicable to Base directly: Base has no DSpark head)
- https://github.com/ggml-org/llama.cpp/issues/33091 · open · The published DSpark drafter has `markov_w1` [256, 201024] (padded) and the loader checks it against the target's unpadded n_vocab. The drafter also has **no `markov_w2`**, so it cannot load even after the w1 fix [S].
- https://github.com/ggml-org/llama.cpp/issues/33040 item 5 · DSpark on 2x5060Ti: plain 44.88 t/s; n_max 2: 52.43 (acceptance 0.469); n_max 3: 47.74 (0.357); prose prompts flat [S].
- https://github.com/ggml-org/llama.cpp/issues/23268 (comment by oetiker) · ngram-mod at temp 0 on Inkling Q8_0 (uses checkpoints) loops forever: replay after a checkpoint restore re-verifies, and a near-tie token (24.2188 vs 24.2500) flips with batch shape. Fixed by #33373 [S].

### Chat / server (instruct-only; low relevance to Base)
#32745 (raw grammar gives empty content; working as intended), #32753 (`reasoning_effort:none` gave 0.9), #32800/#32818/#32830/#32966/#33667 (lazy tool grammar triggers; "empty grammar stack" 500s are often downstream of NaN/garbage first tokens; tool_choice required/none broken), #32836 (reasoning budget re-arms), #32802 (varloop omits the tool name), #32849 (Responses API phase), #33054 (LoRA names `.linear.`, `o_proj.gate_proj`), #32812/#34954 (mmproj load crashes), #32969 (PDF DPI). All read [S]; their main lesson for us: **a NaN/garbage first token shows up as an unrelated parser error**, so log raw ids.
Load-time warning "special_eos_id is not in special_eog_ids" appears in logs for every GGUF (#32732, #33325, #33667 [S]). Base EOS 199999 handling needs a check.

### Architecture/process
- https://github.com/ggml-org/llama.cpp/issues/34081 · open · Four looped archs have four loop implementations, with two opposite `block_count` conventions. The saver writes the expanded slot count, so a save/load round trip fails for looped archs [S]. Lesson: **store physical layers once and derive slots; the round trip must be tested**.
- #27359, #29491 (Inkling 1 support requests, stale-closed) [S].

## 3. Apple/Metal datapoints found (none on M4 Max with mainline)
- M3 Ultra, IQ4_NL, `-fa 1`: tg128 28.7 to 32.1 (#32940), 31.1 to 33.8 (#32947, chunked command-buffer commit; "decode graph ~7k nodes, encoding the 2nd command buffer takes several ms per token"), pp512 712-734 [S].
- M3 Max, IQ4_NL: pp512 497.84, tg128 32.20; with fixed gates 533.99 / 35.52 (#33773) [S].
- Metal NVFP4 support landed in #32825. Metal indexed-bias FA (#32808) is **still open**, so Metal Inkling either falls back to the dense mask or FA runs on CPU [S].
- M4 Max appears only in #32745 (unsloth fork, no perf numbers). The M4 Pro appears in #32802 (varloop tool call, no perf).
- For comparison, mlx-lm PR #2086 on M4 Max reports 39.3 tok/s (in docs/research/PLAN_FINAL.md:994 [SR], not re-read here).

## 4. Traps for ix (see the structured output for test ideas)
1. Shared loop weights must keep pass-specific scale/metadata identity (#32704).
2. Buffer lifetimes per pass: a staging copy shared by 3 passes keeps 12 layers' worth alive at once (#32910/#33256).
3. MoE expert cache keyed per visit stores 3 copies (#32744/#33130).
4. Per-visit KV/conv state must live with the weights (#32718/#33058/#34412).
5. Corruption persists in the prefix/KV cache (#32778).
6. Batch-shape-dependent kernels break verify == decode identity (#31472, #23268).
7. The tokenizer needs `ignore_merges` (#32798).
8. Padded vocab 201024 vs 200058: alignment (#33228), extra copy (#34150), drafter shapes (#33091).
9. A silent CPU fallback for one dtype/op (#33326/#33369).
10. A dense rel-pos bias is O(n_kv x n_tokens x heads) and leads to OOM and int32 overflow (#32757, #32804).
11. Short-K matmuls (K = 2..16) on GEMM paths (#32732 odd K and hipBLAS, #33444 Hexagon, #32855 operand order).
12. Fusions silently stop matching after allocator/graph changes (#33424, #34369, #34883). Assert the fusion count per token.
13. A rounding change at the L2-clip threshold edge (#32940).
14. Save/load round trip of looped geometry (#34081).
15. Many small dispatches per token: 5.7k to 2.6k kernels per decode token after fusion (#33060). The Metal command-buffer encode stall is several ms per token (#32947).
