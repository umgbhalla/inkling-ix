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

## Reading prompts on the matrix units, 2026-12-28

Eleven chat prompts from Spec-Bench (tools, rag, summarization), 727 to 1,000 tokens each, 9,481 predictions, Instruct. All numbers [M].
Each engine form against ref/run.py on the CPU. Means over texts, +- is the standard error over texts.

| Form | Loss minus reference | KL to reference | Same top token |
|---|---|---|---|
| Exact order (IX_EXACT=1) | -0.097 +- 0.040 | 0.348 | 0.830 |
| Matrix units (default) | -0.013 +- 0.035 | 0.331 | 0.837 |
| Control: exact order, larger NVFP4 tiles in blocks of 16 | -0.019 +- 0.038 | 0.334 | 0.831 |

The matrix form is as close to the reference as the other two. These prompts react strongly to the last bits: any two forms differ by a KL of about 0.3,
against 0.02 on the text above. The exact order has a lower loss than the reference itself on 8 of 11 texts. The cause is not known, so the matrix form
gives up about 0.08 nats against it on this kind of text. The texts are prompts, so this is the loss on tokens of users and documents, not on answers.
