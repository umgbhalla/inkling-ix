# K/V short conv: the first time tokens mix

Each key channel has 4 learned taps (`k_sconv.weight` [1024, 1, 4]):

    k_new[t] = ( w0·k[t−3] + w1·k[t−2] + w2·k[t−1] + w3·k[t] + k[t] ) / √5

Values get the same with `v_sconv`; queries do not. Slots before the first token are 0.

This is not the only way information moves. It is a small local pre-mix. Attention comes next and reads every earlier token directly: the last 1,024 in local layers, all of them in global layers.

![07-kv-conv](img/07-kv-conv-1.png)

<details><summary>Printed output</summary>

```text
STEP 7: K/V short convolution: the FIRST time tokens mix
Every one of the 1,024 key channels has its own 4 learned weights (k_sconv.weight: 1024 x 4).
Each token's new key = weighted sum of the SAME channel in itself and the 3 tokens before it,
plus the token itself once more, divided by sqrt(5):

   k_new[t] = ( w0*k[t-3] + w1*k[t-2] + w2*k[t-1] + w3*k[t] + k[t] ) / sqrt(5)

Values get the same treatment with their own weights (v_sconv.weight). Queries do NOT.
Before the first token there is nothing, so those slots count as 0.

Worked example: token "_mat", key channel 354 (a channel with large weights):
       _sat   k = -0.203   x  w = +1.891   = -0.3835
        _on   k = +2.794   x  w = +2.203   = +6.1565
       _the   k = +0.695   x  w = +1.781   = +1.2382
       _mat   k = +0.526   x  w = -0.367   = -0.1930
       _mat   k = +0.526   (added once more, the "residual")
   sum = +6.8183 + +0.5256 = +7.3439,  / sqrt(5) = +3.2843   <- new key value

Now "_mat"'s key carries a bit of "_the", "_on" and "_sat". Next (step 8): clip q and k to a
```
</details>

