# ENGINE-MERGE-VERIFY — independent review of int/startup-live + Local-KV on merged main [M]

Date: 2026-12-22. Owner: ix-metal. Base `aa939ec`; reviewed/verified `origin/int/startup-live`
(187415b MAP_SHARED weights, 11977f0 ixprobe exit status, d75845b lease wake, 0a087c4 bounded
local KV) as merged into `origin/main` (`ba77d82`; ix-lean merged independently after our review).

## Review
- `Weights.swift` `mmap(...PROT_READ, MAP_SHARED)`: checkpoint stays immutable/read-only; pages
  remain shared when Metal first touches them (cold first-token startup gain; ox-astra measured
  1.936/1.931 -> 0.707/0.713 s fresh process). Safe.
- `probes/harness/ixprobe`: preserves actual command exit status (nonzero can never be clean),
  keeps first failure across repeats, and wakes waiting leases on release with timeout/fallback.
  `bash -n` OK; `test_exit.py`, `test_wait.py`, `test_lease.py` all rc=0.
- `KVLayout` / attention_all: global visits keep `cap` rows; local visits keep ring
  `min(cap, 1024)` rows; only cache addresses are masked (`pos & 1023`), while absolute positions
  still drive `first`, relative bias, conv history, and accumulation order. Disjoint per-visit spans.
  - Host layout test (`engine/tests/kv_layout.swift`, capacities 1..524288): all 48 visits and
    addresses in-bounds; combined KV bytes at cap 8192 = **436,207,616** (vs 1,610,612,736 full).
  - Metal ring test (`engine/tests/kv_ring.swift`, clean ixprobe `METAL-perf2-engine-kv-ring`):
    scores/outputs identical across rotations 1024/1025/1735/2047/2048/2049/4096; global history
    retained (`Local scores and outputs matched in each rotation. Global history retained.`).

## Merged-tree verification (before vs after startup/local-KV)
- Full 26-token trace **byte-identical** (`TRACE_IDENTICAL=0`, clean `METAL-perf2-engine-merge-trace`);
  128/128 greedy IDs match pre-merge baseline.
- `engine/check.py`: final y error 0.8091 (same as baseline); `engine/loss.py`: engine 1.1169
  vs reference 1.1144 nats, same top token 1.000, GPU pick=argmax 1.000.
- Clean paired decode A/B (`METAL-perf2-engine-merge-ab`, BASE/NEW/NEW/BASE):
  base `aa939ec` 65.1 / 66.0 tok/s (15.35 / 15.12 ms GPU) vs merged 66.2 / 65.5 tok/s
  (15.10 / 15.27 ms) — decode neutral (local rings save memory, no decode speed claim);
  warm prompt startup ~0.60–0.65 s vs first cold 1.80 s (shared-page effect; controlled startup
  measurements in E-LOAD).
- Profile of `ba77d82` (`METAL-perf2-engine-ba77-profile`, clean=1): prompt 26 tokens in 0.61 s;
  profile 63.9 tok/s / 15.59 ms GPU. Top stages: expert_nvfp4 3.953 ms, dense q/k/v/gate 3.366 ms,
  wo_conv 1.556 ms, attention_all 1.097 ms, attn_res 0.670 ms, head_screen5f 0.657 ms,
  attn_res_norm 0.641 ms, expert_mxfp8 0.579 ms, gate gemv+quant 0.466 ms, rms_norm ~0.39 ms.

## Additional rejected micro-variants (trace-identical, no gain) [M]
- **head_screen5f aligned-load**: replaced 5 byte loads/8 codes with two aligned u32 loads + shift
  extract. Full trace byte-identical; preliminary paired decode +0.5 tok/s, but subsequent pairs
  and profiles were contaminated by an unleased external `engine/build/ix state` GPU run
  (transient system-wide 2x slowdown), then an isolated attempt showed no reproducible gain.
  Reverted; not adopted.
- **attention_all hybrid shared/device score buffer**: use threadgroup `scores[1024]` for local
  windows and device `score` only for global pos>=1024 (avoids device barrier on short contexts).
  Full trace byte-identical (`METAL-perf2-engine-hybrid-trace`), but isolated ABBA kernel
  microbench (`probes/metal-undoc/attention_ab.swift`, clean `METAL-perf2-attn-kernel-ab`,
  outputs hash-equal) measured:
  ```
  ATTN_ALL_AB old_us=43.12 new_us=44.25 speedup=0.975x
  ```
  Hybrid is 2.6% slower on the stage (extra 4 KB shared scores / branch), so reverted; device
  score-buffer version stays.
- Clean paired engine A/B on the merged tree (`METAL-perf2-engine-merge-ab`) remains the
  authoritative decode comparison since later A/B runs saw simultaneous direct-ix GPU overlap
  (confirmed by ix-astra at 04:15 UTC).
