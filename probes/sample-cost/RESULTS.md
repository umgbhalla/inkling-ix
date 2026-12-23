# Sampling cost of RedHat guesses — result [M]

14 Instruct prompts (he0-3, mt121-130), 128 generated target tokens each, fixed seed 12345, T=0/0.7/1.0.
Target picks use exact full 200,058-row bf16 unembed in stock `head_dot`/`dense_chain` order; T>0 is
`argmax(30*tanh(logit/30)/T + gumbel(row, absolute_position, seed))`, T=0 greedy. RedHat drafter:
way A is the stock greedy 7-guess chain; way B is the same 7x16 candidate shortlist and per-lane
selector reduction in Metal, scoring `selector_score/T + gumbel(candidate_id, n+1+slot, seed)` and
chaining the picked id. All 14x3 runs clean=1 (one mt130 T0.7 first run clean=0 due external CPU
load 1009.5%, clean rerun used). Pick verification from dumped scoreA/scoreB/G passed every slot;
noise mismatch 0 at every anchor; nonfinite scores 0; T0 sample!=greedy 0.

T0 trajectory equality vs plain: he0 128/128 tokens equal `ix-plain generate IX_DRAFT=0 IX_CHUNK=256`.
(T0 uses the same Engine single-token greedy head path; remaining prompts not separately plain-run.)

## Kept guesses per full 7-guess round and tok/s [E]

Rounds simulated along the sampled trajectory: remaining R tokens after anchor, k=min(7,R-1),
emit 1+matched, never past R; tails k<7 and k=0 priced separately at C[k]/C[0]. Cost model:
RedHat draft 2.45 ms + Instruct check C[k] ms (C=(14.26,20.48,23.05,25.23,28.10,30.41,32.63,35.29));
no copy drafting, no pacing adaptation. Per-prompt mean tok/s (unweighted) and aggregate (all
emitted tokens / all modeled ms) shown.

| T | way | kept/full | tokens/full | per-prompt tok/s | aggregate tok/s | full-only agg tok/s |
|---:|---|---:|---:|---:|---:|---:|
| 0 | A/B | 4.064 | 5.064 | 133.3 | 127.9 | 128.9 |
| 0.7 | A greedy | 3.503 | 4.503 | 119.0 | 111.7 | 112.1 |
| 0.7 | B shared noise | 3.595 | 4.595 | 121.4 | 114.8 | 114.8 |
| 1.0 | A greedy | 2.858 | 3.858 | 100.9 | 92.8 | 94.3 |
| 1.0 | B shared noise | 3.146 | 4.146 | 108.0 | 101.1 | 103.0 |

Paired per-prompt tok/s gains vs T=0 (same prompt/seed):
- A: T0.7 -10.7% (range -34.9..+9.2), T1.0 -23.7% (-61.2..+4.1).
- B: T0.7 -8.8% (-27.4..+12.0), T1.0 -17.7% (-59.9..+16.4).
- B vs A: T0.7 kept +0.091/round (+2.4% tok/s mean, -4.4..+11.4);
  T1.0 kept +0.289/round (+8.3% tok/s mean, -7.0..+21.2).

## Slot-1 shortlist coverage and P(match|present)

First guess (slot 0), 16 candidates; conditional match among positions where target token is in the
shortlist:
| T | coverage | P(match|present) A | P(match|present) B |
|---:|---:|---:|---:|
| 0 | 0.996 | 0.904 | 0.904 |
| 0.7 | 0.989 | 0.864 | 0.896 |
| 1.0 | 0.970 | 0.811 | 0.869 |

Tails: 20/22/18/38/39 tail rounds for T0/T0.7 A/B/T1.0 A/B; mean tail kept 2.05/1.73/1.94/0.82/0.95.
One shared seed across prompts reuses noise on overlapping absolute positions; this is a paired pilot,
not 14 independent draws. Full-vocab target, truncated 16-candidate drafter only. Evidence:
probes/results/sample-cost/T{0,0.7,1.0}/ and probes/results/clean/METAL-sc-*; replay.txt.
