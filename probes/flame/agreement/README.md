# Repeated-state agreement

The CPU hashes data only after the command buffer completes. Each of
100 repetitions [S] starts with empty KV, history and pick buffers in
the same process. The engine reads the chat prompt, runs 16 plain
GPU-fed steps and checks 8 inputs [S]. The last pick supplies the anchor.
The first 7 prompt IDs [S] supply the proposed continuation.

The report counts distinct SHA-256 digests for each buffer. Keys, values
and history are sampled before and after the check. The picks digest
covers every generated ID and the unused sentinel slots. The final-state
digest covers the last prompt vector, every plain output and every check
row. A change in any digest fails the probe after all runs. This tests
repeatability within one build and input.

Build with `bash probes/flame/agreement/build.sh`. The GPU coordinator
sets `MODEL` to the Instruct weights and runs from the main checkout [S].

```sh
p=probes/flame/agreement/build
bash scripts/budget.sh
probes/harness/ixprobe FL-agree --repeat 1 --timeout 300 --lease gpu,mem -- "$p/agreement" "$MODEL" "$PWD/$p/ix.metallib" engine/tests/data/chat.ids
```

The host checks the GPU duration after each command and rests for
3 seconds after 1.2 seconds of GPU time [S]. The limit is 2 seconds
per burst [S].
