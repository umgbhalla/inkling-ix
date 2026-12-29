# Attention: scores, sink, gate, output projection

For each head and each earlier token j:

    score = q̂_t · k̂_j / √128 + bias_t[t − j]      (future masked)
    weights = softmax over {earlier tokens + sink}
    result = Σ weight_j · v̂_j   → × σ(gate)   → 24 heads glued [3072] → × wo_ud → [2304]

The output projection is 14.2 MB and 14.2 MFLOP per token [S]. At layer 0, many heads send most of their attention to the sink and the gates are mostly 0.1 to 0.25. The attention output is small, rms about 0.10 against x0's 1.06 [M].

![11-attention](img/11-attention-1.png)

![11-attention](img/11-attention-2.png)

![11-attention](img/11-attention-3.png)

<details><summary>Printed output</summary>

```text
STEP 9: attention. Every token asks "which earlier tokens matter to me?" and pulls in their values.

For each of the 24 heads, for token t looking at earlier token j:
   1) content score  = q_t . k_j / sqrt(128)      (kv head = q head // 3: GQA)
   2) + rel bias      bias_t[distance t-j]
   3) future tokens (j > t) are forbidden: causal. The model must not see what comes next.
   4) softmax over the real tokens + the SINK slot (score z_t). Weights sum to 1.
   5) result = sum of weight_j x v_j                (128 numbers per head)
   6) x sigmoid(gate)                               per-number volume knob
   7) glue 24 heads -> 3072 numbers, x wo_ud (3072 -> 2304): back to the stream width.

Token "_mat", head 1, attention weights:
      The  0.018  #
     _cat  0.112  ######
     _sat  0.092  #####
      _on  0.050  ###
     _the  0.163  #########
     _mat  0.000  
     SINK  0.564  #################################

"_mat": rms of attention output 0.101 (x0 rms was 1.059).
Token 0 ("The") can only look at itself (and the sink): nothing earlier exists.

Next (step 10): one more short conv on this 2304-wide output (attn_sconv), then it joins
```
</details>

