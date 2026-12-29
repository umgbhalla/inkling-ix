# Layer 0 attention input: depth mix and RMSNorm

Every layer first builds its input by mixing the stored states (the depth mix, AttnRes). At layer 0 the block list B is empty, so the input is just P = x0, with no mixing. That input goes through RMSNorm with `layers.0.attn_norm.weight`, giving **h** [7, 2304].

At layer 0 nothing but the token itself is involved, so h is also a pure function of the token id.

![05-attn-input](img/05-attn-input-1.png)

<details><summary>Printed output</summary>

```text
STEP 4: layer 0 input = the depth mix (alpha)
A layer normally builds its input as a weighted mix of everything saved so far:
   input = a0*x0 + a1*B1 + a2*B2 + ... + aP*P      (weights a come from a softmax)
At layer 0 nothing is saved except x0, so there is nothing to mix:
   input = x0          (7 x 2304, unchanged)

STEP 5: RMSNorm 1 (layer 0 has its own gain: layers.0.attn_norm.weight)
Same 5 steps as before, per token:  h = input / rms(input) * gain0

      The  rms of x0 = 1.0844
     _cat  rms of x0 = 1.0344
     _sat  rms of x0 = 1.0008
      _on  rms of x0 = 1.0126
     _the  rms of x0 = 1.0914
     _mat  rms of x0 = 1.0593
        .  rms of x0 = 1.2257

x0 is no longer size 1 (the embedding gain changed it), so this time the division matters.

first 6 positions of "_cat":
   x0        -1.062 +1.258 +0.302 +0.405 -0.383 -0.161
   / rms     -1.027 +1.216 +0.292 +0.391 -0.370 -0.155
   gain0     +0.777 +1.258 +1.414 +0.867 +1.141 +1.008
   h         -0.798 +1.529 +0.412 +0.339 -0.422 -0.157

Still one token at a time. Next (step 6): h is multiplied by 6 weight matrices to get each
```
</details>

