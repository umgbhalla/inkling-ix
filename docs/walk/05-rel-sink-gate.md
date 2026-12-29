# Rel, sink, gate: what they are and where they come from

**Rel: a learned relative-position bias.** There is no RoPE and no position embedding. Each token's 16 rel numbers per head, times a learned 16 × 1,024 table (`rel_logits_proj.proj`), give one bias per distance 0 to 1,023, added to the attention score. Each token therefore picks its own near-or-far preference, per head.

**Sink: an "attend to nothing" slot.** Softmax must hand out 100%. The sink is an extra slot whose score z comes from the token and whose value is zero. Share kept for real tokens = σ(lse − z).

**Gate: a per-number volume knob.** out = result × σ(g), with g from the current token. It can switch a head, or parts of it, off.

Where they come from (dates from memory, not re-checked):

| Idea | Earlier work | Inkling's twist |
|---|---|---|
| Rel | Shaw et al. 2018 learned relative positions; T5 per-bucket bias, 2019; ALiBi fixed linear bias, 2021 | the bias curve is computed per token |
| Sink | first-token sinks seen in StreamingLLM (Xiao et al. 2023); Evan Miller "softmax off by one", 2023; gpt-oss learned sink per head, 2025 | the sink score is computed per token |
| Gate | Qwen "Gated Attention for LLMs" (Qiu et al. 2025), Qwen3-Next; gating from LSTM (1997), GLU (2016) | |

![08-rel-sink-gate](img/08-rel-sink-gate-1.png)

![08-rel-sink-gate](img/08-rel-sink-gate-2.png)

![08-rel-sink-gate](img/08-rel-sink-gate-3.png)

![08-rel-sink-gate](img/08-rel-sink-gate-4.png)

![08-rel-sink-gate](img/08-rel-sink-gate-5.png)

<details><summary>Printed output</summary>

```text
REL = learned relative-position bias. This model has NO position embedding and NO RoPE.
Attention by itself cannot tell "1 token back" from "5 tokens back". This adds that.

How: each token makes 16 numbers per head (rel, from step 6). They are multiplied by a
learned 16 x 1024 table, giving one bias for every distance 0..1023. That bias is ADDED
to the attention score:   score(t, j) = q_t . k_j / sqrt(128)  +  bias_t[distance t-j]
So each token, per head, decides how much it prefers near or far tokens.

Token "_mat", head 1, looking back:
      The  distance 5   content +0.39   bias +1.96   total +2.35
     _cat  distance 4   content +1.64   bias +2.52   total +4.16
     _sat  distance 3   content +1.23   bias +2.72   total +3.96
      _on  distance 2   content +0.20   bias +3.16   total +3.36
     _the  distance 1   content +0.16   bias +4.37   total +4.53
     _mat  distance 0   content +3.80   bias -6.70   total -2.90

Since when: learned relative position in attention: Shaw et al. 2018; one learned bias per
distance bucket: T5 (Raffel et al. 2019); fixed linear distance bias: ALiBi (Press et al. 2021).
Inkling's twist: the bias curve is computed from the token itself (16 numbers), so it changes
per token. (Paper dates from memory, not re-checked.)
SINK = a fake extra key that means "nothing". Softmax always hands out 100% of the attention.
With no useful token to look at, a head would still be forced to pick something. The sink
gives it a place to dump attention. The dumped part contributes zeros.

How: the token makes one number z per head (sink, from step 6) = the score of the fake key.
   share kept for real tokens = sigmoid(lse - z),  lse = log(sum of exp(real scores))
High z: the head mostly attends to nothing, its output shrinks toward 0.

Token "_mat", share each head keeps (1 = all real tokens, 0 = all to the sink):
   0:0.31  1:0.44  2:0.90  3:0.40  4:0.85  5:0.80  6:0.24  7:0.03  8:0.22  9:0.81  10:0.05  11:0.06  12:0.99  13:0.21  14:0.99  15:0.21  16:0.03  17:0.17  18:0.01  19:0.00  20:0.04  21:0.10  22:0.46  23:0.04

Since when: big models were found to dump attention on the first token as a makeshift sink
(StreamingLLM, Xiao et al. 2023); "softmax off by one" (Evan Miller 2023) proposed the empty slot;
gpt-oss (2025) has a learned sink per head. Here the sink score is computed from the token, so
it changes per token. (From memory, not re-checked.)
GATE = a per-number volume knob on the attention result.
Attention mixes values of other tokens. The gate, computed from the CURRENT token, decides
how much of each of the 128 numbers of that mix to let through, per head:

   out = attention_result * sigmoid(gate)        sigmoid squeezes gate into 0..1

Why: without it, a head must always write its mix into the stream. With it, the token can
switch a head (or parts of it) off. It also adds a non-linearity right after attention.

Token "_mat", head 0, first 8 of 128 numbers:
   result      +0.31 -0.29 -0.10 +1.01 -0.34 -0.76 +0.72 +0.15
   sigmoid(g)   0.13  0.25  0.19  0.22  0.12  0.14  0.10  0.76
   out         +0.04 -0.07 -0.02 +0.22 -0.04 -0.10 +0.07 +0.11

Since when: sigmoid gates on attention output, studied in "Gated Attention for Large Language
Models" (Qwen team, Qiu et al. 2025), used in Qwen3-Next; gating itself goes back to LSTMs (1997)
and GLU (Dauphin et al. 2016). (From memory, not re-checked.)
```
</details>

