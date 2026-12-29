# Clips: bounded q, k, r and unit-rms v

Each head's vector gets a maximum length. The direction is kept and only the length shrinks:
- q × learned scale, capped at 22.63 (= 16√2)
- k capped at 22.63
- v divided by its own rms
- r × scale, capped at 8

The largest score q·k alone can give is 22.63² / √128 = 45.3. At layer 0 on this sentence, the q/k cap never triggers, while r is clipped on 117 of 168 head vectors [M, numpy reference].

![10-clips](img/10-clips-1.png)

![10-clips](img/10-clips-2.png)

<details><summary>Printed output</summary>

```text
STEP 8: cap the size of q, k, r and normalize v, BEFORE attention.

Why: score = q . k / sqrt(128). Long q or k vectors give huge scores, softmax then puts ~100%
on one token and training becomes unstable. So each head's vector gets a maximum LENGTH:
   q: multiply by a learned per-number scale (q_l2_clip.scale 24 x 128), then if its length
      > 22.63 (= 16 x sqrt 2), shrink it to 22.63. Direction is kept, only length is capped.
   k: same cap 22.63, no scale.
   v: divided by its own rms -> every value vector has rms exactly 1 (no gain).
   r: (the 16 rel numbers) scale rel_l2_clip.scale, cap at length 8.
Max possible score from q.k alone: 22.63 x 22.63 / sqrt(128) = 45.3. Bounded by design.

Layer 0 is local, so no log-length factor here (only global layers 5, 11, 17, 23 have it).

Token "_mat":
   q length per head : 5.2 7.0 8.5 11.0 8.2 6.2 11.7 5.4 7.7 7.3 7.9 10.4 3.8 12.2 3.7 6.7 5.9 7.3 8.2 7.5 6.6 11.4 6.5 9.8
   k length per head : 11.5 12.0 10.3 10.6 11.8 10.8 12.3 7.4
   v rms per head    : 1.83 1.56 2.14 2.52 4.48 2.48 2.56 1.41
   r length per head : 9.7 17.9 1.6 1.3 30.5 38.6 21.9 4.6 24.7 24.1 20.8 18.0 34.6 38.6 20.8 5.5 4.5 21.0 17.8 15.5 11.1 1.5 31.6 1.3

How often the cap actually bites in this sentence: q 0/168, k 0/56, r 117/168 head-vectors clipped.

Next (step 9): the actual attention. Every token's q against all earlier k, + rel bias, softmax
```
</details>

