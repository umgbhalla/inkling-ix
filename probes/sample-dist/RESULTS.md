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

9 of the 22 groups had more other CPU load than our timing runs allow. That can slow a draw down but not change it, so no speed is taken from this test.

Top-10 4-sigma failures 0 at both T. Pass rule p>0.001. Seeds 0..11999 were clean 4000-seed
groups; 12000..19999 clean 1000-seed groups with nominal heat (no seed twice). Evidence:
`probes/results/sample-dist-flat/` (`check_T0.7.txt`, `check_T1.0.txt`, chunk bins, clean tags
`METAL-dist-flat-*`). Old peaked prefix (he0 last prompt token, top1 p=0.998926) has only the
128-seed shard so far (top1 128 vs expected 127.86, df=1); full 20k peaked top1-vs-rest not run.
