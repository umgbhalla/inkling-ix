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

## Expert time breakdown, T=512, both orders [M]

Diagnostic arms of the main rowpair/thin kernels; same routes/tiles/placement; clean=1 all 8 runs.
These are separate substitutions/deletions and must NOT be added as shares.

| arm | what it changes | grouped per256 ms | interleaved per256 ms | avg vs control |
|---|---|---:|---:|---:|
| control | main kernels | 179.944 | 183.543 | — |
| unpack | E2M1-to-unsigned-nibble substitution across ALL NVFP4 widths | 173.127 | 173.968 | -4.5% (upper bound) |
| partial | deletion experiment: drop incomplete wide (16/8) tiles only, thin kept | 146.570 | 145.655 | -19.6% (deletion bound; removes 29,402/196,608 valid users = 15.0%, 3,015/13,360 wide tiles = 22.6%) |
| arith | wide-only substitution: MMA replaced by vector adds | 138.958 | 145.682 | -21.7% (substitution control, changes dependency/occupancy) |

Labels per ix-astra #878: unpack is an E2M1-to-unsigned-nibble substitution across all NVFP4
widths; arith is a wide-only substitution; partial is a deletion experiment. No additive shares.
Control hashes match the earlier ordering test (hash13_last/hash2_last identical at T=512);
unpack changes only the NVFP4 visit-0 hashes and leaves MXFP8 last-visit hashes identical.
Evidence: probes/results/clean/METAL-wide-bd-*.
