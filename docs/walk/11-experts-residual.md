# Experts and the residual update: layer 0 done

**What an expert is.** One expert is an ordinary small MLP (feed-forward block) with its own weights: W13 (2304 → 2 × 1152, gate and up halves interleaved) and W2 (1152 → 2304). Layer 0 has 128 of them. For each token, the router picks 8 and runs only those. The outputs are added, each already scaled by its router weight inside the activation.

- It is not a separate model and not a topic specialist by design. "Expert" is the historical name (Jacobs et al. 1991, "Adaptive Mixtures of Local Experts"; Shazeer et al. 2017 brought it to large networks).
- What an expert ends up specialising in is learned and usually hard to name. Often it is token-level or syntax patterns more than topics. On this sentence `_cat` and `_mat` share their top expert, 93.
- The point is capacity at low cost. Each layer holds 128 MLPs of weights, but a token pays for 8: about 127 MFLOP and about 36 MB read per token-layer at batch 1, against about 2 GFLOP if all 128 ran [E: from shapes].
- Batching: different tokens pick different experts. 7 tokens touched 32 of 128 here. At cluster scale this is what expert parallelism spreads across devices, and why routing balance (the router bias) matters.

**NVFP4.** The weights are 4-bit: e2m1 codes ±{0, .5, 1, 1.5, 2, 3, 4, 6} × an e4m3 scale per 16 × amax/2688 per expert. That is 0.5625 bytes per weight. Activations are quantized to 4-bit as well before each matmul (refmath Q2).

**Expert math:** act = 4tanh(g/4) · σ(g) · 25tanh(u/25) · γ_k. This is SwiGLU with caps on both sides.

**Residual update (block border):** B = [x0], P = A + F. P is nearly orthogonal to x0 (cos 0.05 to 0.24 [M]), so layer 0 writes new information next to the embedding instead of editing it. Layer 1 starts with a depth mix over [x0, P] using `attn_queries.0`.

These are numpy f32 reference numbers, with 4-bit rounding ties approximate. They are not the bit-exact engine.

![16-experts](img/16-experts-1.png)

<details><summary>Printed output</summary>

```text
STEP 13: the 8 experts. Each expert = a small 2-matmul MLP. Weights are 4-bit (NVFP4).

13a  unpack 4-bit weights (expert 93, row 0, first 16 numbers = one block):
   4-bit codes   1  5  3  7  6  5  2 14 11  3  9 15  1 15 11  4
   code->value   0.5    3  1.5    6    4    3    1   -4 -1.5  1.5 -0.5   -6  0.5   -6 -1.5    2     (codes mean 0,.5,1,1.5,2,3,4,6 and minus)
   x block scale 48 (8-bit e4m3, one per 16)   x amax/denom = 0.3311 / 2688   (one per expert)
   = real weights +0.0030 +0.0177 +0.0089 +0.0355 +0.0236 +0.0177 +0.0059 -0.0236 ...
   storage: 0.5 byte/weight + 1/16 byte scale = 0.5625 B vs 2 B bf16  (3.6x smaller)

13b  per token: quantize input to 4-bit too, then for each of its 8 experts:
   h13 = W13 x u^     2304 -> 2304, rows alternate gate / up  -> g [1152], u [1152]
   act = 4tanh(g/4) * sigmoid(g) * 25tanh(u/25) * weight_k     ("capped SwiGLU")
   y   = W2 x quant(act)   1152 -> 2304
   F   = y_1 + ... + y_8   (weights already inside act)

   "_mat":
     slot 0  expert  93  weight 2.54   |g|max  1.85  |u|max  1.77   output rms 0.417
     slot 1  expert  78  weight 1.02   |g|max  1.72  |u|max  2.48   output rms 0.186
     slot 2  expert  95  weight 0.82   |g|max  2.37  |u|max  2.25   output rms 0.125
     slot 3  expert  32  weight 0.81   |g|max  1.63  |u|max  1.83   output rms 0.117
     slot 4  expert  24  weight 0.65   |g|max  1.83  |u|max  1.97   output rms 0.103
     slot 5  expert  46  weight 0.67   |g|max  1.95  |u|max  1.74   output rms 0.091
     slot 6  expert 122  weight 0.61   |g|max  1.79  |u|max  1.72   output rms 0.084
     slot 7  expert  63  weight 0.88   |g|max  1.94  |u|max  1.93   output rms 0.121
   4-bit input error for "_mat": rms(quant - exact) / rms(exact) = 0.088

13c  merge: sum 8 experts -> conv 4 taps (mlp_sconv) -> F [7,2304]

STEP 14: residual update. Layer 0 is a block border:
   B = [ x0 ]        the embedding is closed and kept as block 0 for every later layer
   P = A + F         the new running partial. Layer 1 starts from (B, P).

      The   rms A 0.172   F 0.554   P 0.621    cos(P, x0) +0.154
     _cat   rms A 0.186   F 0.617   P 0.713    cos(P, x0) +0.133
     _sat   rms A 0.237   F 0.410   P 0.545    cos(P, x0) +0.053
      _on   rms A 0.209   F 0.518   P 0.620    cos(P, x0) +0.162
     _the   rms A 0.160   F 0.319   P 0.425    cos(P, x0) +0.237
     _mat   rms A 0.196   F 0.319   P 0.448    cos(P, x0) +0.090
        .   rms A 0.160   F 0.295   P 0.398    cos(P, x0) +0.178

Numbers are a numpy f32 reference (4-bit rounding ties approximate), not the bit-exact engine.
```
</details>

