# Walk: one sentence through Inkling-2-Mini, layer 0

"The cat sat on the mat." traced through every operation of layer 0 with the real weights, from text to the state that layer 1 starts from. Every number is computed from the checkpoint by the scripts in [code/](code/), a numpy f32 reference. It is not the bit-exact engine; for exact math see [spec/refmath.md](../../spec/refmath.md).

[M] measured by these scripts, [S] from tensor shapes or a source, [E] estimate.

| # | Chapter | What happens |
|---|---|---|
| 1 | [Text to x0](01-text-to-x0.md) | tokens → embedding rows → RMSNorm → x0 |
| 2 | [Attention input](02-attention-input.md) | depth mix (identity at layer 0) → attn_norm → h |
| 3 | [Projections](03-projections.md) | h × W → q, k, v, rel, gate, sink |
| 4 | [K/V short conv](04-kv-conv.md) | first token mixing, 4 taps |
| 5 | [Rel, sink, gate](05-rel-sink-gate.md) | what each is, with history |
| 6 | [Local vs global](06-local-global.md) | windows, the 5:1 pattern, who started it |
| 7 | [Clips](07-clips.md) | bounded q, k, r; unit v |
| 8 | [Attention](08-attention.md) | scores + bias + sink → weights → v → gate → wo |
| 9 | [Strips and graph](09-strips-and-graph.md) | isometric views and the full dataflow graph |
| 10 | [Mix and router](10-mix-router.md) | attn conv → depth mix [x0, A] → top 8 of 128 |
| 11 | [Experts and residual](11-experts-residual.md) | what an expert is, NVFP4, SwiGLU, B = [x0], P = A + F |
| 12 | [Precompute ideas](12-precompute.md) | table by id for layer 0 |
| 13 | [Layers 1 to 4](13-layers-1-4.md) | the (B, P) state, depth mix over [x0, P], P accumulating |
| 14 | [Full pass](14-full-pass.md) | all 48 visits + head; per-token predictions, logit lens, loop controllers |
| 15 | [Design choices](15-design-choices.md) | why each choice, second-order effects, repo findings, references |
| 16 | [Loop and drafter states](16-loop-states.md) | which hidden states matter, measured over 6 texts |

![layer 0 dataflow](img/15-flow-1.png)

## Rebuild

    IX_MODEL=~/models/Inkling-2-Mini-Instruct python -I docs/walk/code/build.py

It needs numpy, matplotlib, `tokenizers<1` and graphviz `dot`. It runs on the CPU and takes about 2 minutes. The full pass reads about 10 GB of weights through mmap.

Interactive: in IPython with `IPYTHON_KITTY_GRAPHICS=1`, exec the code files in build.py order and call the step functions (`step1()`, `emb()`, `next4()` … `next13()`).
