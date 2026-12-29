# The whole of layer 0 as pictures: isometric strips and the dataflow graph

Three views of the same computation:
1. **Isometric strip:** every tensor, left to right, with an example and the compute per token.
2. **Matmul strip:** every multiplication drawn as A × W = C, with real dimensions on the edges and FLOPs underneath. Red = weight matmuls, the cost at batch 1.
3. **Dataflow graph:** every split (yellow), merge (blue), weight matmul (red) and state (purple), from token ids to the state layer 1 starts from.

![12-iso-strip](img/12-iso-strip-1.png)

<details><summary>Printed output</summary>

```text
Isometric strip of everything so far. Red = the heavy parts (weight matmuls). Next: step 10, attn_sconv, then the MoE.
```
</details>

![14-iso-matmul](img/14-iso-matmul-1.png)

<details><summary>Printed output</summary>

```text
Red = weight matmuls, the cost at batch 1. Scores grow with text length T; everything else per token is fixed.
```
</details>

![15-flow](img/15-flow-1.png)

<details><summary>Printed output</summary>

```text
Layer 0 as a dataflow graph: splits (yellow), merges (blue), weight matmuls (red), state (purple).
Ends where layer 1 starts: B = [x0], P = A + F.
```
</details>

