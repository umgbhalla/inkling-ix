# 18 · Moonshots: do not read bytes you can prove you do not need

All speeds are ceilings at 500 GB/s [E] unless tagged.

## The bar on this exact machine class (M4 Max 40-core, 64 GB)
- MLX, official weights: 39.3 tok/s [S].
- reflexivity engine, lossy IQ4_NL: 65.8 tok/s without drafting [unverified, HF blog in notes/hf-discussions.md].

## M1 Certified output head (token-exact)
Read a 5-bit head (0.302 GB) instead of 0.93 GB, prove which rows can still win, read only those in full.
Sampling: Gumbel-max with fixed seeded noise turns sampling into argmax, so the same bound covers temperature > 0.
Real activations: median 5 rows left, worst 3,778 of 200,058 [M, probes/results/REAL-ACTIVATIONS.md]. Too many rows left -> read the full head.

## M2 Bit-identical speculation
With M1's fixed noise per position, the target's token is a deterministic function of (prefix, seed). Accept a draft iff it equals that token.
Output is then bit-identical to no speculation, stronger than L2. Cost: may accept fewer drafts than rejection sampling. Measure both.

## M3 Zero-skip experts (exact): PARKED
At most 12.7% of NVFP4 expert bytes sit under exact zeros [M], below our 15% kill line, and column-first storage would complicate the kernel.
The proofs stay. Revisit only if everything else is done.

## M4 Lossless bf16 code: ADOPTED LATER
Update: a later kernel ([whole.metal](../engine/kernels/whole.metal)) made it faster, writing 68 to 73 tokens/s [M]. It is in the engine. The first attempt, below, was not.

Bit-exact, but not reliably faster [M, ix-astra]. Three cold sweeps over 144 real matrices: fixed 12-bit takes 0.90, 1.15 and 1.15 times the time of the best raw kernel. Head: 1.15, 1.22, 0.81.
What did win: ix-astra's paired raw kernel uses 19-27% less GPU time than our first raw kernel on every dense sweep, same bits. That is the new bar.
Retry only with a decoder that beats the paired raw kernel in repeated cold sweeps.

## M5 Expert-aware drafting
8 neighbouring tokens use 28.8 distinct experts [M], where random routing gives 51.6. Drafting is far cheaper than we assumed.
Next: choose drafts by expected accepted tokens per new expert byte, not by probability alone.

## M6 Copy mode
For edits, code and quoting, prompt lookup gives long drafts for free. If every token is accepted (M1 only, no M4):

| Tokens per step | GB | tok/s ceiling |
|---|---|---|
| 1 | 5.03 | 99 |
| 4 | 7.60 | 263 |
| 8 | 9.81 | 408 |
| 16 | 12.64 | 633 |

## M7 Never prefill twice
Save KV + conv state to SSD, keyed by token prefix + weights + cspec hash. 128K context is ~4.5 GB. Recompute ceiling is ~144 s; reload is about a second at several GB/s. Bit-exact by R2.

## Stack
| | M1 only | M1 + M4, if M4 ever pays |
|---|---|---|
| no drafting | 5.03 GB, 99 tok/s | 4.41 GB, 113 tok/s |
| 8-token steps, 3.84 accepted, 0.64 GB drafter | 184 tok/s | 195 tok/s |

3.84 is the Instruct figure (traps.md); Base is unmeasured. Reading memory is the only limit modelled here, GPU arithmetic is not.
Goal: **>= 100 tok/s exact on ordinary text, >= 300 in copy mode.**

## Killed
- 1-pass self-draft (spec/17).
- Running different loop passes of different tokens side by side to share weight reads: plain batching shares more for the same tokens in flight.

## Next experiment
Done for one published drafter, DFlash2: on Base it gives 3.45 tokens per step on code and 1.54 on prose [M], from two prompts. A replay on more texts puts it at about break-even [E], so it is off by default. See [probes/speculation](../probes/speculation/README.md).

## Proof status (lean/spec, no sorry, standard axioms only)

| Idea | Theorem | What the engine still owes |
|---|---|---|
| M1 | NoLoss.screen_sound, bounds_transfer, SumError.error_bound, SumError.certified_head | Row error norms, |h| and the radius computed with upward rounding, rounding margin included; the final cap, temperature and noise computed monotonically; NaN or Inf -> full head |
| M2 | NoLoss.spec_bit_identical | Same bits for a token whether run alone or in a batch |
| M2 in the engine | DraftLoop.engine_eq_plain: rings of 32 and 1,280 rows, steps of up to 29 tokens, stale rows of rejected guesses, any drafter | A chunk equals one-token steps (tested, matrix part proved in SumOrder); the Lean model matches the Swift loop and what each kernel reads (by eye) |
| M3 | NoLoss.zero_skip (reals), zero_skip_float (any rounding, fixed order) | Hardware fact: fma(w, 0, acc) = acc for finite w and acc other than -0. Columns must stay in their original SIMD lane |
| M4 | BlockCode.decode_encode, encode_lt | The packer checks exponent <= top and the width for every block |

These prove the ideas. No kernel is proved yet. The first real one is ix-metal's 5-bit head: 1788 -> 704 us per token (2.54x), same bits as the ordinary head on 151 of 151 real positions [M, probes/results/METAL-PERF2-HEADSCREEN.md]. It still lacks the rounding margin below.

**Rounding margin for M1.** For a kernel whose additions form a tree of depth d with n additions: error <= ((1+u)^d - 1) * sum|h_k q_k| + (1+u)^d * n * eta, with u = 2^-24 and eta = 2^-126. By Cauchy-Schwarz sum|h_k q_k| <= |h| |q|. For d = 48 and |h| = 183 that is about 0.0005 per kernel, against a 5-bit radius of about 8, so the margin costs nothing.

## Prior art (found by search 2026-12-22)
- M1: CSV-Decode (arXiv 2511.21702) and certhead (PyPI) already do certified heads. certhead reports a 2-bit first stage pruned nothing, which fits our 3-bit result.
- M2: drafter-invariant speculative decoding with shared Gumbel noise (arXiv 2408.07978).
- M4: DFloat11 (2504.11651), Unweight (Cloudflare), NyoomFloat12 (NeurIPS 2026). No Metal version found.
- Bit-exactness: Certunda (arXiv 2612.12468) specifies each stored bf16 as the exact result rounded once, certifies the fast result, and recomputes the 2-8% it cannot certify. Its cost in small-batch decode is 1.6-2.2x the same kernel uncertified, on GPUs, not on Metal.

## Measured on the real engine, 2026-12-22 [M]
| What | tok/s |
|---|---|
| llama.cpp 1.2.0, NVFP4 GGUF with Q8 attention and head, same Mac | 42.0-43.1 |
| engine/, first version, official weights | 32.4 |
| + controllers, block mixing, bias (ix-lean) | 41.8 |
| + SIMD router (ix-astra) | 53.3 |
| + certified 5-bit head (ix-metal) | 56.7 |
| + quantiser (ix-astra) | 61.4-62.4 (runs had CPU noise; ix-astra's clean pair 62.4-62.6) |
| + expert decode (ix-astra), attention and norms (ix-metal), one sum order (ix-lean) | 66.3-66.5 |
| + norm weights cached, attention loops unrolled (ix-metal), tensor lookup and bindings (ix-astra) | 68.2-69.1 (four clean runs; a fifth fell to 40.0 in a clock dip) |

| Reading a 1,208-token prompt | tok/s |
|---|---|
| llama.cpp 1.3.0 build, same file as above | 360 |
| engine/, one token at a time | 49 |
| + chunks of 32, then 128 tokens, 4x4 tiles | 195, then 258-295 |
| + matrix instruction, 256 tokens | 365 |
| + thin tiles for small expert groups | 401 (three clean runs, 3.01 s each) |
| + dense chains in parallel (ix-astra), prompt attention loops (ix-metal) | 430 (three clean runs, 2.81 to 2.82 s) |

Any chunk size gives the same bits as one token at a time. Tested on prompts of 151 and 1,359 tokens, not proved.
Accuracy on 1,600 tokens: engine loss 1.6724, reference 1.6754, difference -0.0030 +- 0.0064. The remaining gap (KL 0.0193) is the size
of the model's own sensitivity to addition order (0.0192), see probes/results/LONG-ACCURACY.md.
What makes equal bits across chunk sizes possible: Apple's 8x8 matrix instruction adds as a plain fused chain, and the one-token kernels now add in the same order
(probes/chunk-mm/README.md). Copy drafting, 400 greedy tokens, same tokens with and without [M]: 58.8 -> 165.6 tok/s after a 151-token chat prompt that ends up
repeating itself, 40.4 -> 80.8 after a 1,208-token prompt made of repeats, no change on fresh code, prose and the 26-token prompt.
An 8-token step costs about 59 ms against 15 ms for one token, so drafting needs about 4 accepted tokens per step to pay.

Decode rows: greedy, 26-token prompt, 127 tokens.
Router, head and quantiser kept all 128 tokens. The controller and block mixing change altered sum order: loss 2.088 against 2.130 for ref/, tokens differ.
Drafting on Base: see probes/speculation/README.md. The published drafter gives 3.45 tokens per step on code and 1.54 on prose.
