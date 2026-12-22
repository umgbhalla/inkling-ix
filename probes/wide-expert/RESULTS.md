# Grouped vs interleaved expert tile ordering — result [M]

Base model, real captured routes from 2048 tokens of s1.ids, main 32-row rowpair (16/8 users) and
thin 4/2 kernels, same tiles and output placement. Each arm one clean ixprobe run; GPU ms for all
48 visits x both projections (w13+w2).

| T | grouped ms | per 256 ms | interleaved ms | per 256 ms | inter vs grouped | SHA w13/w2 |
|---:|---:|---:|---:|---:|---:|---|
| 256 | 208.961 | 208.961 | 207.592 | 207.592 | -0.66% | equal |
| 512 | 358.360 | 179.180 | 363.826 | 181.913 | +1.52% | equal |
| 1024 | 734.004 | 183.501 | 741.764 | 185.441 | +1.06% | equal |
| 2048 run 1 | 1531.475 | 191.434 | 1553.466 | 194.183 | +1.44% | equal |
| 2048 run 2 (reversed) | 1542.074 | 192.759 | 1555.238 | 194.405 | +0.85% | equal |

Interleaving is under 5% slower at every T: rereads are cheap (cache or not the limit), so the
read-once kernel is dropped per ix-opus stop rule. Current expert stage ~179-193 ms per 256 tokens
for T>=512; T=256 209 ms. Next: measure 4-bit unpacking and part-filled tile cost.

Evidence: probes/results/clean/METAL-wide-{T256,T512,T1024,T2048}-* and METAL-wide-capture1.
