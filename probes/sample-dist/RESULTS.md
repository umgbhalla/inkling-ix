# D-SAMPLE distribution test result [M]

Flat state chosen by logits only before drawing (rule ix-opus #1113): among every position of the
128 recorded Instruct T=0 answer tokens of the 14 prompts, count ids with `20000*p >= 5` at T=0.7.
Best: **he3 answer offset 39** (sequence position 168, prefix length 169, prompt P=129), **count=132**
(>=20 required). Saved as `probes/results/sample-dist-flat/flat_prefix.ids` / `flat_state.ybin`.

All paths through engine kernels (`pk/D-SAMPLE-CLI` head 96948b9, probe 5be8c0a):
single screen pos0, wide x2/x3/x4/x8 with the token in every slot (slot t vs single pos t),
forced full fallback, argmax_part_final.

| T | N | buckets | df | chi2 | p | sumO/sumE | path mismatches |
|---:|---:|---:|---:|---:|---:|---|---:|
| 0.7 | 20,000 | 64 | 63 | 55.157 | 0.7486 | 20000 / 20000 | 0 |
| 1.0 | 20,000 | 64 | 63 | 56.326 | 0.7112 | 20000 / 20000 | 0 |

Pass rule p > 0.001. None of the ten most likely tokens was off by 4 sigma or more, at either temperature.

Seeds 0 to 19,999 ran in 11 groups per temperature, of 1,000 to 4,000 draws. No seed ran twice. The run limits
were set wider than for timing: 9 of the 22 groups had more other CPU load than our timing runs allow. That can slow a draw
down but not change it, so no speed is taken from this test.

An older test point, the last prompt token of he0, is no evidence about frequencies: its top token has p = 0.998926, so 128 draws expect
only 0.14 other tokens. It only showed that all paths agree. The raw results are kept on our Mac and are not in this repository.
