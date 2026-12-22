# ENGINE-HEADSCREEN — certified 5-bit head wired into engine/ [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-HEADSCREEN` (from `8a8a0c4`).
Wires `engine/kernels/head_screen.metal` into `engine/Engine.swift` head block; table built by
new `engine/build_head.py` into `engine/build/head_table/` (316.9 MB: codes/scales/rowerr, built
once from official unembed with `ref/ixref/head_screen.py`'s `build_table`). `engine/*.swift`
head-only edits: new head buffers/loading in init, `indirect` dispatch helper, and the 7-step head
pipeline (GPU hnorm -> screen5f -> reduce/compact -> indirect gather -> indirect guarded fallback ->
pick). No other engine files touched.

## Reproduce
```
python3.12 engine/build_head.py MODEL/model-00001-of-00001.safetensors   # one-time ~20 s CPU
bash engine/build.sh                                                    # engine/build/ix + ix.metallib
ixprobe <id> --lease gpu -- engine/build/ix generate MODEL t1.ids 128
```
Baseline is raw `gemv("unembed.weight") + argmax_part + argmax_final` at `8a8a0c4`.

## Gate: token equivalence [M]
- 128 greedy IDs from `t1.ids` (`COUNT=128`) are **identical** to the original raw-head
  `a2f0361` clean run (`probes/results/clean/engine-decode/run-1.out`) and to our rebuilt raw
  baseline: `orig_count 128 head_count 128 equal True`.
- `engine/check.py` on a full 26-token trace against `vectors/t1_trace.npz` completes cleanly
  (`final y error 0.8799`, same trace as raw since head only affects logits/token; next tokens
  printed).
- `engine/loss.py` on the 26-token text: engine loss **1.1181** nats vs reference **1.1144**,
  top-1 0.880 vs 0.840, same top token 0.962, mean KL 0.00486, GPU pick = argmax of its y
  **1.000** (same as raw head; head change does not touch visits).

## Decode benchmark (clean ixprobe, same prompt `t1.ids`, 128 tokens) [M]
| build | tok/s | ms wall | ms GPU/token | clean |
|---|---:|---:|---:|---:|
| raw head baseline (`8a8a0c4` rebuilt, clean run) | 32.3 | 30.93 | 30.88 | 1 |
| raw head reference (`a2f0361` committed) | 32.4 | 30.82 | 30.77 | 1 |
| **certified 5-bit head (wired)** run 1 | **33.6** | 29.80 | 29.78 | 1 |
| wired run 2 | **33.6** | 29.80 | 29.77 | 1 |
| wired run 3 | **33.5** | 29.82 | 29.78 | 1 |

- Head wiring saves **~1.0 ms/token** GPU (30.88 → 29.78 ms) and raises decode from 32.3 to
  **33.5–33.6 tok/s (+3.8–4.0%)**, with all 128 greedy IDs unchanged. The remaining head cost
  (~1.1 ms) is close to the theoretical 317 MB / ~500 GB/s screen roof; further engine gains are
  in other stages (route/controllers/attention per ix-lean's profile).
- Raw clean evidence: `probes/results/clean/METAL-perf2-engine-head-{baseline,wired,trace}/`,
  `probes/results/clean/engine-head-check.txt`.
