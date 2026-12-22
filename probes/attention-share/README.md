# Shared reads for prompt attention

[shared.metal](shared.metal) lets 2 or 4 tokens use each key and value they load. Design: [21-prompt-attention](../../spec/21-prompt-attention.md). Not in the engine.

## Same formulas as today's kernel

[check.py](check.py) compared both compiled kernels, one group and one key head per case [M]. Source sha1 `1d5bac7e`.

| Case | 2 tokens | 4 tokens |
|---|---|---|
| Start of the text, local | same | same |
| Start of the text, global | same | same |
| Full window, cache ring wraps (from position 1,270) | same | same |
| Global, past the distance table (from position 1,020) | same | same |

Every output cell of the group: 768 for 2 tokens, 1,536 for 4. Not covered: other key heads, other groups, other positions.

**Slower, so stopped** [M, ix-astra]: +35.5% with 2 tokens and +144.7% with 4 on a full local window, +25.7% global with 2. First order of runs only.

**Still open:** the check with a broken copy (`--broken`), and `narrow.metal`, which tests whether reads are the limit at all.
