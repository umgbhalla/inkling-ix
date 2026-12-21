# Real activations: which ideas survive [M]

Official Base weights (sha256 matches Hugging Face) run by ref/ on CPU, 2026-12-22.
Three texts written or published after the model: a story, a Dec 2026 paper, our own Lean file.
471 positions. Scripts: ref/run.py, probes/activations/real_stats.py.

| Text | Tokens | Loss (nats) | Top-1 |
|---|---|---|---|
| story | 151 | 2.130 | 48.0% |
| paper | 160 | 2.200 | 50.9% |
| code | 160 | 1.769 | 65.4% |

These losses look healthy, but ref/ has NOT been compared with SGLang or transformers outputs yet.

## Experts shared by neighbouring tokens

| Neighbouring tokens | Distinct experts per visit | If routing were random |
|---|---|---|
| 1 | 8.0 | 8.0 |
| 2 | 12.5 | 15.5 |
| 4 | 19.2 | 29.1 |
| 8 | 28.8 | 51.6 |
| 16 | 41.1 | 82.4 |

So 8 tokens cost 3.6x the expert bytes of one, not 6.5x. Same token, next loop pass: 61.6% of experts repeat.
These are neighbouring tokens of real text. Wrong draft tokens may share less.

## Zero inputs
NVFP4 layers: 8.2% of first-matrix inputs and 21.7% of second-matrix inputs are exactly zero, so at most 12.7% of those bytes could be skipped.
MXFP8 layers: none. This is below the 15% kill line in spec/18.

## Certified head, rows left to read in full (of 200,058)

| Bits | Greedy median / p90 / max | Sampled at T=1 median / p90 / max |
|---|---|---|
| 4 | 1,357 / 28,256 / 197,491 | 2,150 / 29,353 / 153,223 |
| 5 | 5 / 143 / 3,778 | 12 / 210 / 2,337 |
| 6 | 2 / 11 / 90 | 2 / 15 / 86 |

3 bits prune nothing. The true winner was kept at every position. 5 bits (0.302 GB) is the choice.
The screen ran in f32 without adding its own rounding error to the bound; the kernel must add it.

## Lossless weight formats (3.503 GB/token raw)

| Format | GB/token | GPU time vs raw |
|---|---|---|
| variable width, simple decoder | 2.632 | 2.3-3.6x (ix-metal, some load on the machine) |
| variable width, ix-astra's decoder | 2.632 | about 1.13-1.14x (under load) |
| fixed 12 bits, outliers in a side list | 2.655 | not measured |

0.59% of 64-weight blocks contain an outlier. Reading those blocks raw keeps the sum order, and costs about 0.02 GB more.
