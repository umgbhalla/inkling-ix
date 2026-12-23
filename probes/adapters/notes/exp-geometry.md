# How the six Inkling adapters relate (weights only)

Labels: [M] measured by me now. [S] source with URL. [E] estimate, arithmetic shown.
CPU only. Looped = layers 6-17 (run three times). Other = layers 0-5 and 18-23.

## Answer

1. **The six share almost the same A matrix. This looks like a shared random start, not shared learning.** Entry-by-entry cosine of A between any two adapters is 0.9992 to 0.9995 over all modules [M]. The size of A still matches a fresh PEFT init (std times sqrt(3n) within 0.5 percent of 1 in the 6 modules checked) [M]. The public recipe fixes `seed=0` [S1].
2. **The learned part, B, is mostly different.** Cosine between two full changes is 0.024 to 0.056, mean 0.035 [M]. A random B on the same A gives 0.000 with spread 0.001 [M]. So the likeness is real but small.
3. **There is a small part common to all six: about 3.7 percent of the energy on average** (2.0 percent for opencode, 6.2 percent for pi) [M, under the one-shared-direction model below]. About 96 percent is specific to each run.
4. **The common part sits in the later layers.** Layers 0-10: mean cosine -0.001. Layers 11-23: 0.060. Peak: layer 18, 0.128 [M]. Depth explains this better than looped versus not looped.
5. **"Specific to the run" is not proven to be "specific to the harness".** There is one run per harness. Two runs of the same harness could differ as much. These files cannot tell.

## What it means for combining

- Because A is common, one rank-32 adapter holds the plain sum of all six with 99.88 percent of its energy (mean over modules, worst 99.56). Six unrelated adapters would keep 57 percent [M].
- So adding all six needs no rank-192 adapter. Rank 32 is nearly exact; rank 64 keeps 99.99 percent [M].
- One fixed A with six B matrices keeps 99.8 percent of each adapter's energy on average, 96.6 percent in the worst module [M]. An engine could swap only B when the harness changes. Leftover error is about sqrt(0.002) = 4.5 percent of the change's norm [E].
- A plain average weakens each adapter. Its strength along any one adapter is about (1 + 5 x 0.035) / 6 = 0.20 of the original [E].
- A plain sum keeps each at strength 1.13 to 1.27 [M], but adds the other five on top. The sum is about 2.65 times as large as one adapter: 1.083 x sqrt(6) [E from M].
- Nothing here says that a sum or average works well in use. That needs task runs.

## Size against the base weight [M]

Frobenius norm of the change over that of the base weight, in percent.

| Adapter | Steps [S2] | All | Looped | Other |
|---|---|---|---|---|
| pi | 100 | 0.153 | 0.152 | 0.153 |
| dsh | 140 | 0.158 | 0.152 | 0.163 |
| hermes | 180 | 0.184 | 0.185 | 0.183 |
| omp | 180 | 0.190 | 0.185 | 0.195 |
| opencode | 180 | 0.194 | 0.195 | 0.193 |
| codex | 200 | 0.213 | 0.214 | 0.211 |

- By module (mean): q 0.176, k 0.175, v 0.185, o 0.189 percent. Largest single module: 0.339 percent.
- On the 32 input directions the adapter reads, the change is larger: 1.6 percent of what the base does there (1.2 to 2.9).
- Largest singular value against the base's: 1.2 percent on average, 5.1 percent at most.
- Size grows with steps. The typical B entry is 1.01 to 1.15 times sqrt(steps) x 2e-5 [E: for pi, sqrt(100) x 2e-5 = 2.0e-4, measured 2.3e-4]. That is the size Adam steps reach if they mostly wander. It fits a large noise share but does not prove one: the learning-rate schedule was not checked.

**Side finding: merging into BF16 loses part of the change.** The change is close to the BF16 rounding step. A merge rounded to BF16 alters only 37 percent of entries, keeps 78 percent of the change along its own direction, and adds error of 63 percent of the change's norm (means) [M]. A separate adapter path avoids this. The effect on quality is not measured.

## Effective rank [M]

Participation ratio, 32 at most. A random B on the same A gives 30.9.

| | All | Looped | Other |
|---|---|---|---|
| Mean | 12.0 | 12.7 | 11.2 |
| Range | 1.3-23.7 | 2.3-23.7 | 1.3-23.0 |

By module: k 19.9, q 11.3, o 9.5, v 7.2. On average 21 of 32 directions hold 90 percent of the energy. So each adapter has a few strong directions and a long weak tail.

## Cosine between the full changes [M]

| | pi | opencode | hermes | codex | omp | dsh |
|---|---|---|---|---|---|---|
| pi | 1 | 0.028 | 0.056 | 0.044 | 0.049 | 0.041 |
| opencode | | 1 | 0.024 | 0.025 | 0.038 | 0.027 |
| hermes | | | 1 | 0.038 | 0.038 | 0.031 |
| codex | | | | 1 | 0.035 | 0.032 |
| omp | | | | | 1 | 0.026 |

Random baselines for these totals (8 draws, 15 pairs each):

| Baseline | Mean | Spread | Largest |
|---|---|---|---|
| Independent A and B, same spectra | 0.0000 | 0.00005 | 0.0001 |
| Real A, random output directions | -0.0001 | 0.0008 | 0.0024 |
| Real A and B, pairing between them scrambled | 0.0005 | 0.0014 | 0.0044 |

The smallest real value, 0.024, is over 5 times the largest random one. No pair stands out as a family; pi-hermes is the closest.

| Layers | Mean cosine | q | k | v | o |
|---|---|---|---|---|---|
| Looped (6-17) | 0.026 | 0.010 | 0.008 | 0.043 | 0.045 |
| Other (0-5, 18-23) | 0.045 | 0.023 | 0.020 | 0.066 | 0.067 |
| 0-5 | -0.002 | -0.002 | 0.001 | -0.004 | -0.004 |
| 6-10 (looped) | 0.001 | 0.001 | 0.001 | -0.001 | 0.003 |
| 11-17 (looped) | 0.042 | 0.017 | 0.013 | 0.070 | 0.071 |
| 18-23 | 0.079 | 0.045 | 0.037 | 0.113 | 0.111 |

- The looped versus other gap is not reliable: -0.018, 95 percent interval -0.049 to +0.014 (resampling layers) [M]. The "other" group mixes the first six layers (none shared) with the last six (most shared).
- Counting looped layers three times gives a mean cosine of 0.031 [M].

## Overlap of input and output subspaces [M]

| Measure (mean over modules) | All | Looped | Other | Random |
|---|---|---|---|---|
| Input, all 32 directions | 0.999 | 0.999 | 0.999 | 0.013 |
| Input, 4 strongest directions | 0.60 | 0.55 | 0.65 | 0.125 (random inside the common 32) |
| Output, all 32 directions | 0.058 | 0.060 | 0.057 | 0.022 |
| Output, 4 strongest directions | 0.028 | 0.028 | 0.028 | 0.003 |

- The first row comes from the common A. It is not evidence of common skill.
- The second row is not explained by the common A alone: the six lean on similar input directions inside it. This may come from which inputs are strong in the model, not from what was learned.
- Outputs overlap about 3 times more than chance, but stay mostly apart.

## Shared part and the rest

Three views, because "shared" has no single definition.

| View | Result | Random |
|---|---|---|
| One shared direction plus independent rests, fitted to the 15 cosines | 3.7 percent of energy (looped 2.9, other 4.6) | about 0 |
| Energy of one adapter inside the 32 main output directions of the other five | 11.6 percent (looped 11.6, other 11.6) | 2.2 |
| Energy of one adapter rebuilt as a weighted sum of the other five | 0.4 to 0.9 percent | about 0 |

Shared energy per adapter in the first view: pi 6.2, hermes 4.2, omp 3.9, codex 3.3, dsh 2.5, opencode 2.0 percent. The fit misses the cosines by 0.004 on average, so one common direction describes them fairly well. In layers 11-23 the mean cosine suggests about 6 percent; in layers 0-10 about none [E: under this model, mean cosine is roughly the shared share].

The common part may reflect common training, not a general coding skill. All six used the same reward type and task families, and four cards (opencode, codex, omp, dsh) name the same 989 tasks [S2].

## How the base was decoded and checked

- **The attention weights are not quantized.** All 120 `attn.w*` tensors are BF16, with no scale tensors beside them. NVFP4 covers the experts, which these adapters do not touch. So there was no NVFP4 or MXFP8 to decode here.
- Decoding: each 16-bit word becomes the top half of a 32-bit float.
- A second decoder (ml_dtypes) gave identical bits on 3 tensors. Reading the bytes in the wrong order gave absurd values (std about 1e37 against 0.0208).
- The local file header is identical to the one published at thinkingmachines/Inkling-2-Mini, and the bytes of those 3 tensors match [S3]. I did not hash the whole file.
- The factor 2 is alpha 64 / rank 32, with `use_rslora` false in all six configs.
- For one module (layer 7, v, pi and codex) I built the full matrices. Norm, cosine and effective rank matched the compact method.

## Limits

- Closeness in weights is not closeness in use. A small shared part can matter a lot, and a large separate part can be harmless noise.
- One run per harness, so harness effect and run-to-run noise cannot be separated. A second run of one harness with another seed would settle it.
- Steps, task lists and some reward settings differ between runs, so pairs are not a clean harness comparison.
- The shared-seed reading rests on the measured A and the public recipe. I did not regenerate the init. The recipe says the released runs used a different launcher (SLURM) from the script I read.
- Random baselines used 8 draws per module. Per-module spreads are rough; totals are steadier. Neighbouring layers are not independent, so the layer interval is approximate.
- All directions count equally here. Real inputs do not use them equally. No activations were measured.
- Attention adapters only. The spheron and nakranivaibhav adapters were not compared.

## Files and sources

- `exp-geometry.csv`: 19,776 rows, one value per layer, module, adapter or pair, and metric, with its random baseline where one applies.
- `exp-geometry-summary.json`: totals, baselines, fits. `exp-geometry.py`: the script. Run `part` on layer ranges, then `join`.
- The layer-range table and the checks came from short throwaway scripts; the summary JSON holds the mean cosine per layer.
- [S1] https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/Inkling-2-Mini/async_grpo_harbor.py (seed=0, adamw_torch)
- [S2] The six cards, https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted and the same name with pi, hermes, codex, omp, dsh. Launcher note: recipe.yaml in the S1 folder.
- [S3] https://huggingface.co/thinkingmachines/Inkling-2-Mini
