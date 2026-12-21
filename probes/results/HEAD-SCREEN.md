# Certified output-head screening [M on weights, PROXY hidden states]

Script: probes/weights/head_screen.py. Official Base unembed, 200,058 real rows, all row norms ~1.0.
Idea: read a low-bit copy of the head, bound each row's error by Cauchy-Schwarz (|h.(w-q)| <= |h| |w-q|), keep only rows that could still win, read those rows in full.

| Bits | GB read | row error, median | candidates left, alignment 0.15 / 0.25 / 0.4 / 0.6 (median) |
|---|---|---|---|
| 3 | 0.187 | 22.7% | all / all / 199,699 / 41 |
| 4 | 0.245 | 9.7% | 198,467 / 3,670 / 2 / 1 |
| 5 | 0.302 | 4.5% | 813 / 1 / 1 / 1 |
| 6 | 0.360 | 2.2% | 1 / 1 / 1 / 1 |

True argmax was kept in every case (24 vectors per cell).
Hidden states are SYNTHETIC: random noise plus one row at a given cosine. Real margins are smaller when the model is unsure. Must be redone on real activations.
Floating-point error of the screen itself must be added to the bound.
