# Grouped vs interleaved expert tile ordering probe (WIDE-EXPERT ordering test)

Uses the current main 32-row rowpair kernel (16/8-user classes) and thin 4/2-user kernels; no new
kernel. Same tiles and same output placement; only tile order in the grid changes:
- grouped: tiles by expert (natural planner order)
- interleaved: round-robin across experts within each width class

Build (CPU only):
```sh
bash probes/wide-expert/build.sh          # probes/.bin/wide-expert/{wide-probe,ix.metallib}
```
Capture real routes for 2048 tokens of a Base prompt in 8x256 chunks (one short GPU run):
```sh
IX_RUN=1 IX_SCRATCH=... probes/.bin/wide-expert/wide-probe \
  MODEL.safetensors \
  PROMPT_2048.ids probes/.bin/wide-expert/ix.metallib capture ROUTES.bin
```
Run one arm (T=256/512/1024/2048; order grouped|interleaved; one command buffer, short run):
```sh
IX_RUN=1 IX_SCRATCH=... probes/.bin/wide-expert/wide-probe \
  MODEL PROMPT_2048.ids probes/.bin/wide-expert/ix.metallib run ROUTES.bin T ORDER
```
Prints `RESULT T ... gpu_ms ... per256_ms ... tiles ... hash13 ... hash2 ...`.
Grouped and interleaved hashes must match; compare per256_ms paired, alternating order.
Stop: interleaving under 5% slower than grouped means rereads are cheap; drop the read-once kernel.

## Current state (handoff)
- Commit dd98f38: ordering probe harness; commit 5fa31db: RESULTS.md (grouped vs interleaved).
- Result: interleaving 0.7-1.5% slower than grouped at T=256/512/1024/2048, hashes equal; rereads
  cheap, read-once kernel dropped.
- Next item: split expert time at T=512 into (a) 4-bit unpacking, (b) part-filled tiles, (c) arithmetic,
  one diagnostic arm each; stop if no single part is over 15% of expert time. Build in
  probes/wide-expert/breakdown*; run only when holding gpu-baton.
