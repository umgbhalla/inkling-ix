# Projections: q, k, v, rel, gate, sink

One matmul from h produces 8,600 numbers per token, which split into six outputs (refmath 4.4):

| Output | Shape | Weight | Purpose |
|---|---|---|---|
| q | 24 × 128 | wq_du | what the token looks for |
| k | 8 × 128 | wk_dv | what the token offers to be found by |
| v | 8 × 128 | wv_dv | what the token hands over when found |
| r (rel) | 24 × 16 | wr_du | the token's distance-bias curve |
| g (gate) | 24 × 128 | gate_attn | volume knob on the attention result |
| z (sink) | 24 | attn_sink_proj | score of the "attend to nothing" slot |

That is 39.6 MB of weights and 39.6 MFLOP per token [S: shapes]. GQA: 24 query heads share 8 key/value heads, 3 to each.

![06-projections](img/06-projections-1.png)

<details><summary>Printed output</summary>

```text
STEP 6: projections. Each token's h (2,304 numbers) is multiplied by 6 learned matrices.

   out = h x W^T        h: 7 x 2304,  W: rows x 2304   ->   out: 7 x rows

   q (query)                W  3072 x 2304  ->  3072 numbers per token = 24 heads x 128   ( 14.2 MB of weights)
   k (key)                  W  1024 x 2304  ->  1024 numbers per token =  8 heads x 128   (  4.7 MB of weights)
   v (value)                W  1024 x 2304  ->  1024 numbers per token =  8 heads x 128   (  4.7 MB of weights)
   rel (position features)  W   384 x 2304  ->  384 numbers per token = 24 heads x  16   (  1.8 MB of weights)
   gate                     W  3072 x 2304  ->  3072 numbers per token = 24 heads x 128   ( 14.2 MB of weights)
   sink                     W    24 x 2304  ->  24 numbers per token = 24 heads x   1   (  0.1 MB of weights)

   all 6 together: 39.6 MB of weights read to do this, for every token step

What each one is for:
   q    what this token is looking for         (one per q head: 24)
   k    what this token offers to others       (only 8 heads: GQA)
   v    what it hands over if picked           (8 heads)
   rel  how this token cares about distance    (16 numbers per head)
   gate how much of the attention result to let through, per head and dim
   sink how much each head may attend to "nothing"

GQA: 24 query heads share 8 key/value heads. q heads 0,1,2 use kv head 0; 3,4,5 use kv head 1; ...
So k and v are 3x smaller than q: less memory to store for every past token.

Still no token has looked at another. Next (step 7): the K/V short conv, where each
```
</details>

