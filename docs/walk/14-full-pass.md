# The full pass: 48 visits, the head, and what each token predicts

`code/full.py` runs the whole model on the CPU: prelude L0-5, three passes of L6-17 with cross-pass messages and controllers, coda L18-23, then the final depth mix, norm, unembed and softcap 30. Global layers use 3 mix queries, separate q/k/v input norms, the dynamic conv and the log-length factor. L20-23 use MXFP8 experts. It is a numpy f32 reference: no bf16 rounding between ops, and 4-bit/8-bit rounding ties are approximate.

**Sanity check: the predictions are right [M].** After "sat" it gives " on" 0.58, after "on" " the" 0.88, after "the" " mat" 0.41, after "mat" "." 0.53. A wrong reference would not produce this.

![full pass report](img/18-full-pass-1.png)

## What it shows

1. **Each answer forms at a different depth** (logit lens: the head applied to the state after every visit) [M].
   - Grammar-level continuations ("on → the", "mat → .", "sat → on") first become top-1 in the middle of **pass 0** (L13 to L16).
   - The content word " mat" after "the" never appears in the loop. It becomes top-1 only in the **coda at L21**.
   - " sat" after "cat" is rank 6 even at the end. With no context, "is"/"was" are better guesses.
2. **The head reads almost only the coda** [M]. The final depth mix puts 0.80 to 0.86 on P (layers 18-23), 0.06 to 0.15 on B3 (pass-2 layers 12-17), and about 0.01 to 0.08 on x0, B1 and B2. The earlier blocks matter through the layers that read them, not directly at the output.
3. **Later loop passes are driven by messages, not restarts** [M].
   - Each pass formally restarts from the prelude state. But at L6 the attention controller keeps only 0.15 (pass 1) to 0.26 (pass 2) of that restart input and adds the message with gain 0.81 to 0.87.
   - The message reads almost only B3 of the previous pass (0.73 to 1.00).
   - keep = 1 − tanh(F·h) ranges from 0 to 2. Values above 1 mean the controller amplifies its input.
   - Second-order: each pass is a refinement of the last pass's late-layer output. That is why passes cannot simply be skipped or shared without loss (see traps.md TRAP on pass exits and KV sharing).
4. **Experts re-picked across passes: 2 to 7 of 8** for "_mat" at L6/L11/L17 [M]. The repo measured a 61.6% re-pick rate on real activations (probes/results/REAL-ACTIVATIONS.md). Second-order: an expert cache across passes cannot just reuse the last pass's set. It was killed earlier because about 0.9 GB is read in between (spec/19).
5. **A sawtooth in write size** [M]. The rms of A and F rises within each 6-layer block and drops at every border, because P restarts at the border and each layer writes relative to its block.
6. **Sink share is high at the start and end of each pass.** Many heads mostly attend to "nothing" in a 7-token text.

<details><summary>Printed output</summary>

```text
FULL PASS: 48 layer visits + head, "The cat sat on the mat.". Running on CPU (~2 min with logit lens)...

1) WHAT THE MODEL PREDICTS AFTER EACH TOKEN (next-token probabilities)
      The -> ' ' 0.15  ' Role' 0.01  ' Import' 0.01  ' Best' 0.01  ' Impact' 0.01   actual next ' cat' rank 1501  p 0.000
     _cat -> ' is' 0.13  ' ' 0.06  ' was' 0.05  "'" 0.04  ' has' 0.04   actual next ' sat' rank    6  p 0.027
     _sat -> ' on' 0.58  ' quiet' 0.05  ' in' 0.04  ' ____' 0.04  ' by' 0.03   actual next ' on'  rank    0  p 0.581
      _on -> ' the' 0.88  ' a' 0.06  ' my' 0.01  ' its' 0.01  ' his' 0.00   actual next ' the' rank    0  p 0.884
     _the -> ' mat' 0.41  ' window' 0.12  ' warm' 0.11  ' ' 0.08  ' chair' 0.03   actual next ' mat' rank    0  p 0.412
     _mat -> '.' 0.53  ',' 0.13  ' and' 0.11  '\n\n' 0.02  ' with' 0.01   actual next '.'    rank    0  p 0.535
        . -> '\n\n' 0.68  ' The' 0.04  ' (' 0.04  ' What' 0.03  ' ' 0.01

2) LOGIT LENS: apply the output head to the state after every visit. When does the right answer appear?
      The -> ' cat'    p after L5 0.00 | pass0 end 0.00 | pass1 end 0.00 | pass2 end 0.00 | final 0.00   first top-1 at never
     _cat -> ' sat'    p after L5 0.00 | pass0 end 0.00 | pass1 end 0.00 | pass2 end 0.00 | final 0.03   first top-1 at never
     _sat -> ' on'     p after L5 0.00 | pass0 end 0.13 | pass1 end 0.30 | pass2 end 0.02 | final 0.58   first top-1 at L16.p0
      _on -> ' the'    p after L5 0.00 | pass0 end 0.83 | pass1 end 0.66 | pass2 end 0.97 | final 0.88   first top-1 at L15.p0
     _the -> ' mat'    p after L5 0.00 | pass0 end 0.00 | pass1 end 0.00 | pass2 end 0.00 | final 0.41   first top-1 at L21
     _mat -> '.'       p after L5 0.00 | pass0 end 0.73 | pass1 end 0.65 | pass2 end 0.90 | final 0.53   first top-1 at L13.p0

3) FINAL DEPTH MIX (output_query): which stored blocks the head reads, per token
      The  x0 embed 0.08  B1 L0-5 0.02  B2 L6-11 0.01  B3 L12-17 0.06  P L18-23 0.84
     _cat  x0 embed 0.04  B1 L0-5 0.02  B2 L6-11 0.01  B3 L12-17 0.07  P L18-23 0.85
     _sat  x0 embed 0.03  B1 L0-5 0.02  B2 L6-11 0.01  B3 L12-17 0.12  P L18-23 0.82
      _on  x0 embed 0.03  B1 L0-5 0.02  B2 L6-11 0.01  B3 L12-17 0.10  P L18-23 0.83
     _the  x0 embed 0.05  B1 L0-5 0.01  B2 L6-11 0.01  B3 L12-17 0.10  P L18-23 0.83
     _mat  x0 embed 0.03  B1 L0-5 0.01  B2 L6-11 0.01  B3 L12-17 0.15  P L18-23 0.80
        .  x0 embed 0.05  B1 L0-5 0.01  B2 L6-11 0.01  B3 L12-17 0.07  P L18-23 0.86

4) LOOP: what the cross-pass controllers do (mean over tokens and channels)
   L6  pass 1   keep(attn) 0.15 gain(attn) +0.868   keep(mlp) 1.16 gain(mlp) +0.888   msg alpha on B3 0.80
   L11 pass 1   keep(attn) 1.38 gain(attn) +0.462   keep(mlp) 1.75 gain(mlp) +0.555   msg alpha on B3 0.96
   L12 pass 1   keep(attn) 1.33 gain(attn) +0.848   keep(mlp) 1.87 gain(mlp) +0.779   msg alpha on B3 1.00
   L17 pass 1   keep(attn) 1.54 gain(attn) -0.002   keep(mlp) 1.23 gain(mlp) +0.205   msg alpha on B3 0.96
   L6  pass 2   keep(attn) 0.26 gain(attn) +0.812   keep(mlp) 1.29 gain(mlp) +0.873   msg alpha on B3 0.73
   L11 pass 2   keep(attn) 1.00 gain(attn) +0.566   keep(mlp) 1.65 gain(mlp) +0.543   msg alpha on B3 0.98
   L12 pass 2   keep(attn) 1.08 gain(attn) +0.863   keep(mlp) 1.80 gain(mlp) +0.849   msg alpha on B3 1.00
   L17 pass 2   keep(attn) 1.41 gain(attn) +0.122   keep(mlp) 1.45 gain(mlp) +0.448   msg alpha on B3 0.99

5) EXPERTS: same layer, different pass. Do the 3 passes pick the same experts? (token "_mat")
   L6   pass0 [31, 34, 49, 64, 71, 85, 91, 105]   overlap p0-p1 3/8  p1-p2 4/8
   L11  pass0 [3, 9, 13, 36, 45, 49, 55, 108]   overlap p0-p1 4/8  p1-p2 7/8
   L17  pass0 [7, 41, 93, 96, 104, 110, 111, 124]   overlap p0-p1 5/8  p1-p2 2/8
```
</details>
