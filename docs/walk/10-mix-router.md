# attn conv, MLP depth mix, router

- **attn_sconv:** the same 4-tap conv, on the 2,304-wide attention output. This gives **A**.
- **Depth mix for the MLP input.** Layer 0 is a block border, so the sources stay separate: [x0, A] with query `mlp_queries.0`. Both are rms-normalized before mixing. The learned weights put 63 to 83% on A [M]. Then RMSNorm with `mlp_norm` gives û.
- **Router:** z = û × gate.Wᵀ (128 scores). Pick by σ(z) + bias, where the bias balances load and is used only for picking. The top 8 are chosen, with weights 8·σ(z_k)/Σσ. On this sentence, 7 tokens × 8 picks land on 32 distinct experts [M].

![13-mix-router](img/13-mix-router-1.png)

<details><summary>Printed output</summary>

```text
STEP 10: attn_sconv. Same 4-tap short conv as step 7, now on the 2304-wide attention output.
   A_t = ( w0*a[t-3] + w1*a[t-2] + w2*a[t-1] + w3*a[t] + a[t] ) / sqrt(5),  per channel, 2304 x 4 weights
   "_mat": rms 0.101 -> 0.196

STEP 11: depth mix for the MLP input. Layer 0 is a block border, so the sources are kept SEPARATE:
   sources = [ x0 (the embedding) , A (layer 0 attention) ],  query = attn_res.mlp_queries.0 [2304]
   score_n = (rmsnorm(source_n) . query) / sqrt(2304);  alpha = softmax over the 2 sources
   u = alpha_x0 * rmsnorm(x0) + alpha_A * rmsnorm(A)
   NOTE: both sources are rms-normalized first, so A being 10x smaller does not matter here.

      The   alpha x0 0.194   alpha A 0.806   ################################
     _cat   alpha x0 0.370   alpha A 0.630   #########################
     _sat   alpha x0 0.364   alpha A 0.636   #########################
      _on   alpha x0 0.206   alpha A 0.794   ###############################
     _the   alpha x0 0.173   alpha A 0.827   #################################
     _mat   alpha x0 0.327   alpha A 0.673   ##########################
        .   alpha x0 0.185   alpha A 0.815   ################################

   then RMSNorm with mlp_norm.weight -> u_hat [7, 2304], the input to the experts.

STEP 12: router. Which 8 of the 128 experts handle this token?
   z = u_hat x gate.weight^T          [7,2304] x [2304,128] = [7,128]   (0.6 MFLOP/token)
   pick = sigmoid(z) + bias          bias = learned load-balancing offset, used ONLY for picking
   top 8 by pick;  weight_k = 8 * sigmoid(z_k) / sum of the 8 sigmoids   (bias NOT in the weight)

      The  experts  34(1.49)  63(1.58)  99(1.25)  26(0.84)  93(0.88)  19(0.74)  24(0.62)  12(0.61)
     _cat  experts  93(4.08)  18(0.99)  46(0.53)  63(0.72)  37(0.51)  79(0.40) 122(0.42) 111(0.34)
     _sat  experts  70(2.36)  79(1.12)  43(1.35)  78(0.85)   5(0.67)  95(0.54)  52(0.67) 118(0.44)
      _on  experts   8(3.20)  16(1.78)  78(0.64)  32(0.55)  95(0.43) 121(0.49) 119(0.42)  70(0.50)
     _the  experts  34(2.67)  12(1.45)  32(1.01)   8(0.58)  18(0.61)  26(0.69) 119(0.50) 101(0.49)
     _mat  experts  93(2.54)  78(1.02)  95(0.82)  32(0.81)  24(0.65)  46(0.67) 122(0.61)  63(0.88)
        .  experts  80(1.67) 115(1.33) 101(1.05)  35(0.71)  13(1.00)  86(0.85)  18(0.82)   5(0.56)

7 tokens x 8 = 56 picks over 32 different experts. Only those experts' weights are read.
```
</details>

