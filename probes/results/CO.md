# Co-execution / sync / thermal probes — M4 Max

All numbers [M] unless tagged.

## GAP-CO-01 — Co-execution slowdown (preliminary)

Probes: `probes/coexec.swift`, `probes/coexec2.swift`, `probes/coexec_cpu.swift`, `probes/sme_load.c`,
`probes/gpu_load.swift`.

| Pair | Alone | Concurrent | Slowdown |
|---|---:|---:|---:|
| GPU 1 GiB read vs 12 CPU FMA-spin threads | 482.0 GB/s | 478.8 GB/s | +0.67% time |
| GPU 1 GiB read vs 12 CPU memory-load threads (~60 GB/s CPU) | 482.5 GB/s | 503.9 GB/s | −4.25% (noise; no slowdown) |
| GPU half MMA (131072 threads, 4 s) vs 12-thread SME f16→f32 load | 15.56 TFLOPS | 15.52 TFLOPS | +0.26% time |
| CPU SME f16→f32, 12 threads | 8.36 TFLOPS | 8.37 TFLOPS | none |

- GPU compute and a full 12-thread CPU SME load ran together with essentially **no mutual slowdown** in this
  clean run (each <0.3% change). [M]
- Caveat: CPU memory load was only ~60 GB/s (not saturating DRAM); ANE + GPU / ANE + CPU pairs were not
  measured; 3×3 matrix with ANE and saturating DRAM traffic is still needed. Anecdotally, 16 Lean compiler
  processes running on all cores coincided with GPU peak dropping to ~6–8 TFLOPS in a contaminated run, so
  OS-wide CPU saturation can still affect GPU clocks/power. Status: CO-01 **partial** (GPU↔CPU-SME pair
  measured; ANE pairs and saturating-load matrix open).

## GAP-CO-02 — Cross-unit sync latency

Probes: `probes/sync.swift`, `probes/lat.swift`.

| Sync path | Latency |
|---|---:|
| empty kernel commit→complete (CPU wall, 2000 samples) | p50 72.0 µs, p90 100.0 µs, p99 123.0 µs |
| CPU→GPU→CPU `MTLSharedEvent` ping-pong (500 samples) | p50 **70.9 µs**, p90 96.9 µs, p99 130.1 µs |
| in-encoder dispatch + `memoryBarrier(.buffers)` | 0.68 µs |

- Shared-event round trip is essentially the same as a single command-buffer commit/wait (~71 vs 72 µs p50):
  the cost is command-buffer submission/scheduling, not the event itself. [M]
- A GPU kernel polling a CPU-written shared-memory flag with a relaxed atomic load timed out (never observed
  the update; `ack=0`, cb error nil) in `probes/sync.swift`; do not rely on that pattern without a proper
  atomic/fence study — use MTLSharedEvent or command-buffer boundaries. [M]
- ANE↔GPU sync latency not measured (Core ML path is host-mediated; private IOSurface/event path not tested).
  Status: CO-02 **partial** (GPU↔CPU measured; ANE paths open).

## GAP-CO-03 — Power/thermal limits under all-unit load

- IOReport `Energy Model` works without sudo (see `PRV-02.md`): 328 channels including CPU/GPU/ANE/DRAM energy.
  Under a ~1.6 s ANE matmul loop: ANE 4171 mJ, CPU 2282 mJ, GPU 156 mJ, DRAM 1408 mJ [M] (agent probe).
- Clean 30 s sustained GPU MMA on AC (display asleep, `probes/sustained2.swift`, no concurrent load): **15.56
  TFLOPS stable throughout** (first5 mean 15.56, last5 mean 15.56, p10 15.55, p90 15.57; 136 samples) — no
  throttling observed in 30 s. A previous 60 s run was contaminated by a concurrent 56 GiB memory-touch probe
  and Lean build and is discarded. [M]
- Still open: all-units co-load with IOReport energy/clock sampling; longer (10 min) thermal soak.
  Status: CO-03 **partial**.

## GAP-PERF-02 — Sustained vs burst on battery/AC, display on/off

- Read-only recon done by the private-API agent (see `PERF-02.md`): AC attached, battery 80% not charging;
  display asleep; `sleep 0`/`SleepDisabled 1`; no thermal warning records. [M]
- AC sustained GPU MMA 30 s: no throttling (15.56 TFLOPS stable, above). Burst peak in short runs: 15.56
  TFLOPS; clean sustained equals burst at 30 s. [M]
- Battery (unplugged) and display-on 10-minute runs are **not run** (requires physical AC change / user
  approval). Status: **partial**.
