# Local and global layers, and who started the pattern

The only difference is how far back attention may look. A **local** layer sees the last 1,024 tokens; a **global** layer sees every earlier token. In each period of 6 layers, 5 are local and the 6th is global: layers 5, 11, 17, 23. Layers 11 and 17 are in the loop, so 8 of the 48 visits are global.

**Terms.** The repeating 5 local + 1 global unit is the *interleaving pattern* or *period* (Gemma 3: "5:1 interleaving"; Hugging Face configs: `layer_types`). In Inkling, a **block** means the AttnRes block, the 6 layers grouped for the depth mix. Inkling made the two coincide; they need not.

**History.** [S] = read in the paper; [S2] = search summaries only.

| Date | Who | Pattern | Window |
|---|---|---|---|
| Jan 2018 | Liu et al., "Generating Wikipedia" (1801.10198) | LMLML: local alternating with memory-compressed [S] | 256 blocks |
| Apr 2019 | Child et al., Sparse Transformer (1904.10509) | "one attention type per residual block, and interleave them sequentially or at a ratio determined as a hyperparameter" [S] | sparse |
| May 2020 | GPT-3 | 1:1 dense / locally banded [S2] | |
| Jun 2024 | Gemma 2 | 1:1 [S2] | 4,096 |
| Jun 2024 | Character.AI blog | 1 global in 6, KV shared across layers [S2] | not verified |
| Mar 2025 | Gemma 3 (2503.19786) | 5:1, local first [S2] | **1,024** |
| Mar 2025 | Cohere Command A | 3:1, global layers NoPE [S2] | 4,096 |
| Apr 2025 | Llama 4 iRoPE | 3:1 chunked, global NoPE + temperature scaling [S2] | 8,192 |
| Aug 2025 | gpt-oss | 1:1, "following GPT-3" [S2] | 128 |
| 2026 | Inkling 2 Mini | 5:1, 6 blocks | 1,024 |

Inkling uses Gemma 3's numbers. Its own changes are in position handling:
- No RoPE anywhere. The rel bias reaches 1,024 distances, the same as the window, so beyond 1,024 a global layer has no position signal. In effect it is NoPE, the Cohere / Llama 4 choice reached another way.
- A log-length factor on global layers only, τ = 1 + 0.1·ln(max((pos+1)/8192, 1)): sharper attention on long texts, like Llama 4's temperature scaling.
- A dynamic K/V conv and separate q/k/v input norms on global layers.

KV memory at 1M tokens: about 31 GiB with this design, against 183 GiB if every visit were global [E: from shapes].

![09-local-global](img/09-local-global-1.png)

![09-local-global](img/09-local-global-2.png)

![09-local-global](img/09-local-global-3.png)

<details><summary>Printed output</summary>

```text
LOCAL vs GLOBAL layers: the only difference is HOW FAR BACK attention may look.

  local layer : a token sees only the last 1,024 tokens (itself included). Older ones are invisible.
  global layer: a token sees EVERY earlier token, back to the very first.

Pattern: in every block of 6 layers, 5 are local and the 6th is global (the diagram's
"5 local layers, then 1 global layer"). Global = layers 5, 11, 17, 23.
Layers 11 and 17 sit in the loop, so they run 3 times: 8 of the 48 visits are global.

Why mix both: local layers are cheap. Their memory and work stop growing after 1,024 tokens.
Global layers carry information across the whole text, so nothing far back is lost:
a fact at token 10 reaches token 900,000 through layer 5, 11, 17 or 23.

At 1M tokens: about 31 GiB with this design, about 183 GiB if every visit were global.
```
</details>

