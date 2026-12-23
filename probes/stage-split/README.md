# Stage split of a 256-token prompt step (main 08b67cf)

Uses the engine's own `Profile` mode and current main kernels; no new kernels and no engine edits.
Matches the old hyperion stage table setup: Base model, cap 2304, chunk 256, `engine/tests/data/prompt.ids`
doubled, prime chunks before start, profiled chunk has heads=1.

Build (CPU only):
```sh
bash probes/stage-split/build.sh      # probes/.bin/stage-split/ix + ix.metallib
```
Run one start position (GPU, under ixprobe):
```sh
IX_RUN=1 IX_SCRATCH=... probes/.bin/stage-split/ix MODEL engine/tests/data/prompt.ids \
  probes/.bin/stage-split/ix.metallib START
```
START=0 is the start of a text; START=1280 is a chunk with the local window full (1024 keys).
Pass a 6th arg `clean` to time the same step without Profile (unprofiled cb_gpu_ms).
If a Base `head_table` is symlinked beside `ix.metallib`, the 5-bit head path is used as in old runs;
without it the engine warns and uses the full head.
