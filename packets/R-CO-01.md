```text
id:         R-CO-01
level:      L4
module:     ix-hwmodel / ix-apple-private
status:     partial
owner:      coordinator (co-execution/TDP web+local research)
depends:    —
produces:   probes/results/CO-TDP.md + TDP-*.txt
acceptance: findings tagged [M]/[S]/[E]; status updated in spec/13
branch:     —
```

# GAP-CO-01 — findings

Status: **partial**. Details: `probes/results/CO-TDP.md`.

Local M4 Max 10 s all-three run: GPU MMA 15.61→14.99 TFLOPS (−4.0%), CPU SME 8.43→8.40 (−0.4%), ANE 9.51→10.64 (no slowdown); SoC rails ~95 W vs GPU-alone 77.5 W. Shared DRAM contention: GPU 1 GiB read 510.4→384.9 GB/s (−24.6%) while ANE streams 302 MB weights; ANE unchanged. Web: FusionML decode cannot benefit from co-execution (bandwidth-bound), prefill CPU+GPU row-split 1.15–1.38×; MacPaw concurrent weight reads add 5/11/5% BW on M2/M3/M4 Pro; alexpospekhov Inkling port ANE drafter cut GPU BW 13.4%, GPU 337.1→291.9 GB/s (−15.5%); Anemll M6 coupling is DRAM not power/clock; dual-path GPU+ANE both −15%.
Per-op/per-layer fragmentation is not sensible for decode; coarse pipelined co-prefill or ANE vision/sidecars only. See CO-TDP.md for sources and recommendations.
