# 14 · Attention kernels: FlashAttention 1/2/3/4 → Inkling on M4 Max

Purpose: say exactly which FlashAttention ideas carry over, which are dead on this chip, and which shortcuts exist
only because of Inkling's attention shape. Each shortcut has an exactness level (spec/00), a proof obligation and a test.
Numbers: [M] measured here, [S] source, [E] estimate.

## 1. What each FlashAttention version actually does

~~~text
naive:   S = QKᵀ (N×N in DRAM) ─▶ P = softmax(S) (N×N in DRAM) ─▶ O = PV          memory O(N²)

FA1:     tile K,V into on-chip SRAM, stream Q blocks past them; online softmax keeps (m, l) per row
         ┌ outer loop: K/V block j ┐
         │  inner loop: Q block i  │   O_i rewritten to DRAM every outer step (extra traffic)
         └─────────────────────────┘   never materialises N×N; backward recomputes S from (m, l)

FA2:     swap loops: outer = Q block (one per threadgroup → parallel over sequence), inner = K/V blocks
         ┌ Q block i stays in registers ─────────────────────────────────────────┐
         │ for j: S=Q·Kⱼᵀ; m'=max(m,rowmax S); P=exp(S−m'); l=l·e^(m−m')+ΣP;    │
         │        O = O·e^(m−m') + P·Vⱼ                                         │
         │ end:   O = O / l   ← normalise ONCE (deferred), not every step         │
         └───────────────────────────────────────────────────────────────────────┘
         + causal: skip blocks entirely above the diagonal; split work across warps by Q rows (no cross-warp reduce)

FA3:     (Hopper) the matmul units got so fast that exp became the bottleneck:
         H100 989 TFLOPS fp16 MMA vs 3.9 T exp/s [S FA3 paper]
         per score (d=128): QK+PV = 512 FLOP → 0.52 ps of MMA, 1 exp → 0.26 ps   ⇒ exp ≈ 50% of MMA time
         so: warp specialisation (producer warps issue TMA loads, consumer warps compute),
             ping-pong: warpgroup A does softmax while warpgroup B does GEMM, then swap,
             intra-warpgroup pipelining (GEMM of block j+1 overlaps softmax of block j),
             FP8 with block scaling + Hadamard "incoherent processing" to tame outliers

FA4:     (Blackwell) exp on the FMA units by polynomial (more exp throughput),
         conditional rescale: only rescale O when the running max grows by more than a threshold
         (exact over ℝ because numerator and denominator use the same stale max)

FlashDecoding (split-KV): decode has 1 query row → one threadgroup can't fill the GPU;
         split the keys into chunks, each chunk gives (m, l, O_partial), merge by log-sum-exp
~~~

## 2. The same arithmetic on M4 Max [M probes/clean/sfu_tput.swift, 3 clean runs; mma from CLEAN.md]

| Unit | Rate |
|---|---|
| simdgroup 8×8 MMA, fp16 / fp32 | 15.6 TFLOPS [M] |
| scalar fma fp32 | 3.97 T op/s (7.9 TFLOPS) [M] |
| scalar fma fp16 | 5.1–7.1 T op/s [M, noisy] |
| fast::exp, fast::exp2, precise::exp2, half exp, fast divide | 1.94 T op/s, all the same rate [M] |
| precise::exp | 1.21 T op/s (1.6× slower) [M] |

~~~text
per score, d=128:      MMA (QK+PV, 512 FLOP)        exp        ~6 scalar softmax ops   rank-16 rel bias (32 FLOP MMA)
H100                   0.52 ps                       0.26 ps    —                       —
M4 Max                 32.8 ps                       0.51 ps    ~1.5 ps                 ~2.1 ps
                       ▲ dominant                    1.6 %      ~5 %                    ~6 %
~~~

**Verdict:** on this chip the matrix units are slow relative to exp. The FA3 problem (exp starving the MMA) does not exist here.
Prefill attention is MMA-bound; decode attention is memory-bound. Port FA2 structure; skip FA3's ping-pong and FP8 machinery.

| Idea | Carries to M4? | Why |
|---|---|---|
| Tiling + online softmax (FA1) | yes | core |
| Q-outer loop, deferred normalise, causal block skip (FA2) | yes | core |
| Split-KV decode (FlashDecoding) | yes | 1 query row per head per step |
| Producer/consumer warp specialisation, TMA (FA3) | no equivalent known | no TMA, no async MMA; async copy undocumented (GAP-ATT-04) |
| Ping-pong softmax/GEMM overlap (FA3) | ~no gain | exp + scalar ≈ 7% of MMA time |
| FP8 + Hadamard (FA3) | no | no fp8 MMA in MSL; int8 MMA unknown (GAP-ATT-05); L4 only anyway |
| Polynomial exp on FMA (FA4) | no | exp is not the bottleneck |
| Conditional rescale (FA4) | yes, and Inkling allows a stronger form (AT-01) | |

## 3. Inkling attention facts that change the kernel (from spec/refmath.md §4)

~~~text
q̂ = clip_L2(q ⊙ scale, θ=16√2) · τ      k̂ = clip_L2(k, θ=16√2)        v̂ = RMSNorm(v) (no gamma)
r̂ = clip_L2(r ⊙ scale, θ=8) · τ          β(t,j) = bf16( r̂_t · proj[:, i−j] )  if 0 ≤ i−j < 1024 else 0
s = ⟨q̂,k̂⟩/√128 + β                       o = Σ softmax(s)·v̂                a = bf16( o ⊙ σ(g) · σ(lse − z) )
no RoPE · GQA 24q/8kv (3:1) · local layers: window 1024 · global layers 5,11,17,23: full causal + τ ≥ 1
τ = 1 + 0.1·ln(max((pos+1)/8192, 1))   → 1.00 below 8K, 1.28 at 128K, 1.48 at 1M [E]
~~~

Measured bias bound [M, from the 24 `attn.rel_logits_proj.proj` tensors fetched by byte range]:
max over layers and distances of ‖proj[:,δ]‖₂ = 2.001 (min over layers 1.676 at L19). So |β| ≤ 8τ·2.001 ≈ 16.0τ.

**Logit bound:** |⟨q̂,k̂⟩|/√128 ≤ (16√2)²·τ/√128 = 45.25τ, so **|s| ≤ 61.3τ** for every score in every layer.
Per row it is tighter: M_t = ‖q̂_t‖·‖k̂‖max/√128 + ‖r̂_t‖·2.001.

**Value bound:** v̂ is RMS-normalised, so ‖v̂‖₂ = √128 and |v̂_c| ≤ 11.32; o is a convex combination, so |o_c| ≤ 11.32.

## 4. Shortcut catalog

| Id | Shortcut | Ladder | Proof / test |
|---|---|---|---|
| AT-01 | **Bounded-max softmax.** Use the per-row bound M_t (from ‖q̂_t‖, ‖r̂_t‖, known before the kernel) instead of the running max. No rescale of O or l ever; one pass over K/V. Fallback: if the final l underflows (row max < M_t − 80, so exp terms fall below fp32 normals, which the GPU flushes [M]), redo that row with the exact max. | L0 identity; L1 vs our cspec; L3 vs SGLang | Lean A3: softmax invariant under any shift; underflow lemma gives when the fallback fires. Test: fallback rate on real activations (GAP-ATT-01). |
| AT-02 | **Sink as denominator.** σ(lse − z) · o = Σe^{s−M}v̂ / (Σe^{s−M} + e^{z−M}). The sink is one extra term in l; no lse, no extra sigmoid. | L0 | Lean A4. Golden vectors vs ix-ref. |
| AT-03 | **Rank-16 relative bias in-kernel.** For a Q tile (Br rows) × K tile (Bc keys), the distances form a band of Br+Bc−1 values: one small MMA r̂_tile(Br×16)·proj[:, band] then a diagonal gather. Decode: one row, β = r̂·proj[:, 0..1023] = 24×16×1024 MACs, trivial. Global layers: tiles with all distances ≥ 1024 skip bias entirely. Must round β to bf16 before adding (L14/L15 order). | L1 | Lean A7: band gather = L14. Bitwise vs ix-ref. |
| AT-04 | **GQA packing.** Load each K/V tile once, use it for the 3 query heads that share it (M = 3 × rows). Decode b=1: M=3 in an 8-row MMA (62% idle, irrelevant because memory-bound). b ≥ 3 fills it. | L1 | Schedule-invariance R1. |
| AT-05 | **No RoPE.** The cache stores final k̂, v̂ (post conv, post clip). Kernel does zero rotary work; τ touches only q (folded before the kernel). | L1 | — |
| AT-06 | **SWA band tiling.** Local layers: each Q tile touches ⌈1024/Bc⌉+1 K tiles; only the 2 edge tiles need a mask. Ring buffer of 1024 (S2). Decode cost constant. | L1 | Lean A5: band tiles cover exactly the window, no key twice. |
| AT-07 | **Bounded P and O.** P ∈ [0,1] and |o_c| ≤ 11.32 → fp16 P and fp16 PV accumulation cannot overflow. | L3 (error bound), FAST only | Error bound proof; measured KL. |
| AT-08 | **Split-KV decode with a fixed split length** (e.g. 1024 keys) chosen by context length only, never by batch size. | L1 (merge order fixed) | Lean A1 (exists) + R2 batch invariance. |
| AT-09 | **Far keys are order-free.** On global layers, beyond distance 1024 there is no position signal (no RoPE, β=0), so attention over far keys is permutation-invariant. KV pages for far keys can sit in any order; exact. Retrieval of only top-scoring far keys is a lossy L4 option. | L0 (order-free) / L4 (retrieval) | Lean: sum over a permuted index set. |
| AT-10 | **Fused epilogue.** σ(g) gate, sink denominator, bf16 round, written straight into the wo GEMM input; o never stored in f32. | L1 | Golden vectors. |
| AT-11 | **Exact attention patterns for interp without slowing the fast path.** Store (M_t, l_t) per (t,h) (8 bytes). Any pattern row, including sink mass e^{z−M}/denom, is recomputed exactly on demand (FA1's backward trick). | L1 | Hook law H-*: hooked run = unhooked run bitwise. |
| AT-12 | **exp2 instead of exp.** precise::exp2 runs at the fast rate (1.94 T/s) while precise::exp is 1.6× slower [M]. Fold log2 e into the score scale. Changes rounding → cspec must define attention with exp2. Accuracy of precise::exp2 not yet measured (GAP-ATT-03). | L1 if cspec says exp2; L3 vs SGLang (which uses ex2.approx) | ulp table vs correctly rounded. |

## 5. Cost picture [E unless marked]

~~~text
decode, per token, b=1:
  local KV read   40 visits × 1024 pos × 8 heads × 128 × 2 (K,V) × 2 B = 168 MB → 0.33 ms at 510 GB/s [M bw]
  global KV read  32 KB × context  → 5.6 GB at 175K (= weight bytes, the crossover)
  weights         5.5 GB → 10.8 ms
  ⇒ attention ≈ 3% of decode below ~10K context; global layers dominate past ~175K

prefill, per token at context T:
  local  40 × 24 heads × 1024 × 512 FLOP ≈ 0.50 GFLOP
  global  8 × 24 × (T/2 avg) × 512 FLOP  ≈ 1.6 GFLOP at T = 32K
  dense+experts ≈ 2 × 5.4 B active ≈ 10.8 GFLOP
  ⇒ attention MMA matters for prefill past ~32K; tile utilisation (GAP-ATT-02) is the lever
~~~

## 6. Proofs to add (lean/)
- A3 shift invariance + underflow condition for bounded-max softmax.
- A4 sink-as-denominator identity.
- A5 SWA band tiling is an exact partition of the window.
- A7 Toeplitz band gather equals L14 bias.
- A8 far-key permutation invariance on global layers.

## 7. Open gaps (also in spec/13)
GAP-ATT-01 … GAP-ATT-07.

## 8. Packets
| Id | Builds | Depends |
|---|---|---|
| K-ATTN-DECODE | split-KV decode kernel: AT-01/02/03/04/05/08/10/11 | C-OP, C-NUM, ix-kv ring |
| K-ATTN-PREFILL | FA2-style prefill kernel with band tiling: AT-01/02/03/04/06/10 | C-OP, C-NUM |
| K-RELBIAS | rank-16 band bias as a standalone op + golden vectors | C-OP |
| L-ATTN | Lean A3/A4/A5/A7/A8 | C-NUM |
| P-ATTN-PROBES | GAP-ATT-01..07 measurements | ixprobe |
