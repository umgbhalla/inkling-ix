# Text to x0: tokens, embedding, embedding norm

The model never sees letters. The tokenizer cuts the sentence into 7 pieces and gives each one an id. Each id selects one row of the embedding table (201,024 × 2,304, BF16, 0.926 GB [S]). The 7 rows stack into X [7, 2304].

The rows are then RMS-normalized with `embed_norm.weight`: divide each row by its root-mean-square, then multiply by a learned gain per column. The tokenized rows already have rms ≈ 1.000 [M], so the gain does nearly all the work. The result is **x0**, the start state: B = [], P = x0.

The embedding plus its norm depends only on the token id, so it can be computed ahead for every id. That is the P1 idea in [12-precompute](12-precompute.md).

The map at the end shows progress as of this step.

![01-tokens](img/01-tokens-1.png)

<details><summary>Printed output</summary>

```text
----------------------------------------------------------------------
STEP 1a. Text -> pieces -> numbers
----------------------------------------------------------------------
sentence: "The cat sat on the mat."

The tokenizer cuts the text into pieces it knows. "_" marks a space before the piece.
Each piece has a fixed number (its id) in a list of 200,058 pieces:

      The  ->  id 371
     _cat  ->  id 151683
     _sat  ->  id 152377
      _on  ->  id 149894
     _the  ->  id 149876
     _mat  ->  id 151131
        .  ->  id 13

So the model never sees letters. It sees 7 numbers: [371, 151683, 152377, 149894, 149876, 151131, 13]

----------------------------------------------------------------------
STEP 1b. Each id picks one row of 2,304 numbers (the embedding)
----------------------------------------------------------------------
The embedding table has one row per id. Row 151683 belongs to "_cat".
Each row is 2,304 numbers. The first 6 of each:

      The: +2.4844  +0.0303  +0.2715  -0.5078  -0.5938  -0.2578  ...
     _cat: -1.1719  +3.1562  +0.8086  +0.4668  -0.4414  -0.3359  ...
     _sat: -0.3652  +1.6719  +1.1719  -0.9453  +1.5156  +0.0752  ...
      _on: +1.7578  +0.4688  +0.8906  -1.3281  -0.3066  +0.0008  ...
     _the: +1.5547  -0.5547  -0.3125  -0.0654  -0.6758  -1.1562  ...
     _mat: -1.8359  -0.9023  -0.7852  -0.8594  +0.4746  -0.3027  ...
        .: +0.8047  -1.0156  -0.5039  +0.0508  +0.6250  -1.2422  ...

These numbers were learned in training. Pieces used in similar ways got similar rows.

----------------------------------------------------------------------
STEP 1c. RMSNorm: make every row the same size
----------------------------------------------------------------------
RMSNorm divides each row by its typical size (root mean square) and multiplies each of
the 2,304 positions by a learned gain. In this checkpoint the rows already have size 1,
so the division changes almost nothing; the learned gain does the work:

   x0 = row / rms(row) * gain

      The: rms 1.0000   ->  x0 starts +2.251  +0.012  +0.101  -0.440
     _cat: rms 1.0000   ->  x0 starts -1.062  +1.258  +0.302  +0.405
     _sat: rms 1.0000   ->  x0 starts -0.331  +0.666  +0.437  -0.820
      _on: rms 0.9999   ->  x0 starts +1.593  +0.187  +0.332  -1.152
     _the: rms 1.0000   ->  x0 starts +1.409  -0.221  -0.117  -0.057
     _mat: rms 1.0001   ->  x0 starts -1.664  -0.359  -0.293  -0.745
        .: rms 0.9998   ->  x0 starts +0.729  -0.405  -0.188  +0.044

x0 is where the model starts: 7 tokens, each a list of 2,304 numbers.
Right plot: compare "The" with "_the", or "_cat" with "_mat". Nothing has looked at
other tokens yet: each token is still alone. Mixing between tokens starts in step 2 (attention).
```
</details>

![02-embedding](img/02-embedding-1.png)

<details><summary>Printed output</summary>

```text
sentence: "The cat sat on the mat."
7 tokens: The=371  _cat=151683  _sat=152377  _on=149894  _the=149876  _mat=151131  .=13

embedding matrix X: shape (7, 2304)  (7 tokens x 2304 numbers each)

   The  [+2.484 +0.030 +0.271 -0.508 -0.594 -0.258 +1.711 -1.516  ...  -0.855 +1.297 +0.131]
  _cat  [-1.172 +3.156 +0.809 +0.467 -0.441 -0.336 +0.475 -0.451  ...  +0.426 +2.453 +0.641]
  _sat  [-0.365 +1.672 +1.172 -0.945 +1.516 +0.075 -1.008 +0.174  ...  +1.148 +0.305 -0.479]
   _on  [+1.758 +0.469 +0.891 -1.328 -0.307 +0.001 -0.220 +0.393  ...  +1.211 -0.816 -0.762]
  _the  [+1.555 -0.555 -0.312 -0.065 -0.676 -1.156 +1.602 -1.383  ...  -0.504 +2.172 -1.305]
  _mat  [-1.836 -0.902 -0.785 -0.859 +0.475 -0.303 -1.812 +0.809  ...  -0.844 +1.445 -2.297]
     .  [+0.805 -1.016 -0.504 +0.051 +0.625 -1.242 +1.672 -0.773  ...  +0.150 +0.273 -1.586]
```
</details>

![03-rmsnorm](img/03-rmsnorm-1.png)

![03-rmsnorm](img/03-rmsnorm-2.png)

<details><summary>Printed output</summary>

```text
STEP 2: embedding RMSNorm   (X -> x0)
Done for each token on its own. Here for token "_cat" (row 1 of X):

  a) square every one of the 2,304 numbers
  b) average them                         mean(row^2) = 1.00005
  c) square root (+ 1e-6 for safety)      rms         = 1.00003
  d) divide the row by rms                -> every row now has rms exactly 1
  e) multiply position i by gain[i]       gain = learned 2,304 numbers, same for all tokens

  x0[i] = row[i] / rms * gain[i]

first 6 positions:
   row   -1.172 +3.156 +0.809 +0.467 -0.441 -0.336
   /rms  -1.172 +3.156 +0.809 +0.467 -0.441 -0.336
   gain  +0.906 +0.398 +0.373 +0.867 +0.867 +0.479
   x0    -1.062 +1.258 +0.302 +0.405 -0.383 -0.161
Every token goes through the same 5 steps with the same gain. Tokens still do not see each other.
x0 is now kept for the whole pass: it is the first entry in the list every later layer can read.
```
</details>

![04-map](img/04-map-1.png)

<details><summary>Printed output</summary>

```text
NEXT, step 4-5: layer 0 takes x0 as its input (the depth mix has only x0 to choose from),
then RMSNorm 1: the same 5 steps as before, but with layer 0's own gain. Still one token at a time.
```
</details>

