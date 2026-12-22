# Accuracy on 1,600 tokens, past the attention window

Text: spec/00-principles.md followed by spec/refmath.md, first 1,600 tokens. All numbers [M], 2026-12-22.
Engine: prompt chunks of up to 256 tokens (`ix hidden`). Reference: ref/run.py on the CPU (660 s). Compared with engine/loss_long.py.

| Positions | Engine loss | Reference loss | Difference | Same top token | KL |
|---|---|---|---|---|---|
| 0-1024 | 2.0235 | 2.0364 | -0.0130 +- 0.0080 | 0.924 | 0.0234 |
| 1024-1599 | 1.0473 | 1.0326 | +0.0147 +- 0.0107 | 0.976 | 0.0121 |
| all | 1.6724 | 1.6754 | -0.0030 +- 0.0064 | 0.942 | 0.0193 |

Control: the same engine, with only the order of additions in the larger NVFP4 expert tiles changed (blocks of 16 columns, not 8).

| Positions | Engine loss | Other order | Difference | Same top token | KL |
|---|---|---|---|---|---|
| all | 1.6724 | 1.6763 | -0.0039 +- 0.0066 | 0.941 | 0.0192 |

So the engine is as far from the reference as it is from itself with another, equally valid order of additions.
The cause is the model's 4-bit rounding of activations: a last-bit change can flip a rounded value.
No loss is visible at this sample size. A systematic difference below about 0.013 nats (2 standard errors) would not be seen here.
One text only. The +- is the standard error over tokens and treats them as independent.
