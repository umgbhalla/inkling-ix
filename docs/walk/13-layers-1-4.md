# Layers 1 to 4: the state every layer reads and writes

x0 is only the embedding. Layer 0's output is not x0. It goes into the partial P. After layer 0:

    B = [ x0 ]        block 0, the embedding, closed at the layer-0 border
    P = A0 + F0       the open partial: everything written since the last border

Every later layer builds its own input with the depth mix, a learned softmax over the closed blocks and P. Layer 1 uses `attn_queries.0`:

    s = α0 · rmsnorm(x0) + α1 · rmsnorm(P)

Then it runs the same pipeline as layer 0 with its own weights. Layer 1 is not a border, so its MLP input mixes [x0, P + A1], and afterwards P ← P + A1 + F1.

**Rule for every layer:** at a border (l = 0, 6, 12, 18), close P into B and restart P. Otherwise, add into P. At layer 6, B = [x0, sum of layers 0 to 5]. Each block is the sum of 6 layers, and the mix reads whole blocks.

`code/layer.py` has one generic local-layer function. It reproduces the step-by-step layer 0 to 1e-7 relative [M]. On "_mat" over layers 0 to 4 [M]:
- **The weight on the raw embedding stays large:** 0.12 to 0.43 at the attention input, 0.32 to 0.40 at the MLP input. The embedding is never washed out, which is the point of keeping it as a separate block.
- **P grows from rms 0.45 to 4.98** as each layer adds A + F, but it stays about 0.13 cosine to x0.

The depth mix rms-normalizes every source, so P's growing size does not drown x0.

![layers 1-4](img/17-layers-1-4-1.png)

<details><summary>Printed output</summary>

```text
LAYER 1, and the whole state picture.

x0 is ONLY the embedding. Layer 0's output is not "x0", it is P. After layer 0 the state is:
   B = [ x0 ]          block 0: the embedding, closed at the layer-0 border
   P = A0 + F0         the running partial: everything layers 0.. have written so far

Layer 1 never sees x0 or P directly. It builds its own input by the depth mix:
   s = alpha_0 * rmsnorm(x0) + alpha_1 * rmsnorm(P)     query = attn_res.attn_queries.0
Then the same pipeline as layer 0 (own weights layers.1.*). Layer 1 is NOT a border, so:
   MLP input  = mix over [ x0 , P + A1 ]   (A1 added into the partial, not a separate source)
   after      : B stays [x0],   P <- P + A1 + F1   (the partial keeps accumulating)

Rule for every layer l:  border (l = 0, 6, 12, 18): close P into B, restart P.  Otherwise: add into P.
So at layer 6, B = [x0, sum of layers 0-5]. Each block = the sum of 6 layers. The mix reads blocks.

(check: generic layer function reproduces step 13 layer 0 to 1.1e-07 relative)

Layer 1, attention-input mix (weight on x0 | weight on P):
      The   x0 0.40 | P 0.60   ########################
     _cat   x0 0.49 | P 0.51   ####################
     _sat   x0 0.34 | P 0.66   ##########################
      _on   x0 0.35 | P 0.65   #########################
     _the   x0 0.36 | P 0.64   #########################
     _mat   x0 0.43 | P 0.57   ######################
        .   x0 0.25 | P 0.75   ##############################

Layer 1, "_mat": top experts 73(2.07) 79(1.63) 49(1.28) 127(0.97) 63(0.87) 123(0.57) 93(0.31) 45(0.31)

Layers 0-4 (all local, all in block 1), token "_mat":
   layer   alpha on x0 (attn in)   alpha on x0 (mlp in)   rms A   rms F   rms P   cos(P, x0)   sink share (mean)
     0             -                     0.33               0.196   0.319   0.448    +0.090       0.65
     1          0.43                  0.37               0.439   0.631   1.280    +0.140       0.28
     2          0.26                  0.35               0.550   0.886   2.208    +0.130       0.25
     3          0.12                  0.40               0.688   1.199   3.440    +0.125       0.09
     4          0.26                  0.32               1.092   1.284   4.975    +0.132       0.35

Next: layer 5, the first GLOBAL layer (3 mix queries q/k/v, separate input norms, dynamic conv,
```
</details>

Next: layer 5, the first global layer. It has 3 mix queries (q, k, v), separate input norms, a dynamic conv and the log-length factor. Then layer 6 is a border, and the loop starts.
