# Speed of one token at far positions

`bash probes/context/build.sh`, then `probes/harness/ixprobe context --lease gpu -- probes/.bin/context MODEL engine/build/ix.metallib 16 512 1024 2048 8192 16384 32768 65536`

The caches hold zeros. Every step does the same reads as a real one, but the tokens mean nothing: this says nothing about accuracy.

## Before

| Position | GPU time, two rounds [M] | tokens/s |
|---:|---:|---:|
| 16 | 14.0, 14.3 ms | 71 |
| 1,024 | 16.9, 16.2 ms | 60 |
| 2,048 | 16.7, 17.2 ms | 59 |
| 8,192 | 20.0, 19.9 ms | 50 |
| 16,384 | 23.5, 23.4 ms | 43 |
| 32,768 | 30.9, 31.0 ms | 32 |
| 65,536 | 45.8, 45.7 ms | 22 |

40 of the 48 layer visits see only the last 1,024 tokens. The other 8 read every earlier key and value: 32,768 bytes per position.
Past 1,024 a step grows by about 0.45 us per position, so those reads run at about 73 GB/s [E], where memory gives 510 [M].
At full speed 65,536 positions would add about 4 ms, not 29 [E].

Reasons visible in `attention_all`: 24 threadgroups for 40 GPU cores, and the three query heads that share a key are in separate groups, so each reads it again.

## After: blocks of 4,096 positions

[attention_far.metal](../../engine/kernels/attention_far.metal), design and isolated timings in [GLOBAL-SPLIT.md](GLOBAL-SPLIT.md). Raw output: run-blocks.txt.

| Position | GPU time, two rounds [M] | tokens/s |
|---:|---:|---:|
| 2,048 | 16.6, 17.2 ms | 59 |
| 8,192 | 18.5, 18.3 ms | 54 |
| 16,384 | 18.8, 18.1 ms | 54 |
| 32,768 | 19.3, 19.2 ms | 52 |
| 65,536 | 21.7, 22.3 ms | 45 |
