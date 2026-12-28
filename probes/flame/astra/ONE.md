# One-token attention

The Cut test builds both stock and candidate Metal kernels from
`98d5535` [S]. The engine matches main at `a3c579b` [M]. The candidate
keeps the first 128 threads for keys and values and the next 128 for
queries [S]. All threads share the bias rows. A SIMD group scores rows
starting at `first + sg` with stride `Team`. For the newest key,
`(pos - first) % Team` reads shared key data. Local addresses wrap at
1280 rows [S]. Each global score with distance at least 1024 [S] omits
the positional bias.

All groups reach each barrier. Groups 0 through 7 [S] read the maximum
over the entire team and accumulate the original eight value chains.
The newest value goes to `(pos - first) & 7` [S]. The last barrier precedes
the original ordered reduction and gate.

Before timing, Cut checks both original specializations against their
wide versions. It forces the early gate in the gated comparison only.
Each path must dispatch the named kernel for all 48 visits and 24 heads
per visit with its expected output projection [S]. Each comparison checks
the query, attention output, global scores, keys, values, history, generated
IDs and final state byte for byte. The timed pairs use the normal packed
path, no captures. The long prompt fills only the latest 256 cache rows
[S] before repeating the same token in both arms.

Reject if either order saves less than 0.20 ms at position 1167 [S].
If the loss at position 25 exceeds 0.02 ms [S], restrict the candidate
to longer contexts. Any byte mismatch rejects the candidate.

Build at the repository root [S].

```sh
bash probes/flame/astra/build-one.sh
```

GPU coordinator commands [S].

```sh
p=probes/flame/astra/build/one
for n in 1168 26; do
  for v in one16 one24 one32; do
    probes/harness/ixprobe FL-astra-$v-$n --repeat 2 --timeout 90 --lease gpu,mem -- env CUT_READ=256 IX_LIB="$PWD/$p/ix.metallib" "$p/cut" "$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors" "$p/ids$n" 1 pair 20 0 1 "$v" || break 2
  done
done
```

## Initial paired results

All captures and lasting states matched [M]. Values are savings per
full token. Positive values favor the wider group. The coordinator
tested the two fastest long-context variants on the short input.

| Variant [S] | Position [S] | Run [M] | Clean [M] | AB ms [M] | BA ms [M] |
| --- | ---: | --- | --- | ---: | ---: |
| one16 | 1167 | 1 | yes | 1.187 | 1.202 |
| one16 | 1167 | 2 | yes | 1.187 | 1.171 |
| one24 | 1167 | 1 | yes | 1.632 | 1.626 |
| one24 | 1167 | 2 | yes | 1.607 | 1.619 |
| one32 | 1167 | 1 | yes | 1.857 | 1.796 |
| one32 | 1167 | 2 | no | 1.853 | 1.802 |
| one32 | 1167 | b1 | no | 1.842 | 1.820 |
| one24 | 25 | 1 | yes | -0.075 | -0.088 |
| one32 | 25 | 1 | no | -0.110 | -0.086 |
| one32 | 25 | 2 | no | -0.112 | -0.115 |

Competing CPU activity affected the rows marked no. Use the original
group for short inputs. The crossover test runs `one32` with ID counts
129, 257 and 513 [S]. For a local visit the visible row count is
`min(pos + 1, KVLayout.window)`. A global visit sees `pos + 1` rows.

The separate multi-block global implementation shares the same score
and value split. It only widens grids with at most 40 threadgroups [S].
That code needs its own engine checks. The single-block timings above
do not measure it.

## Crossover

The coordinator ran each of the following inputs twice. All six runs
were clean and matched both attention paths byte for byte [M].

| Position [S] | First AB ms [M] | First BA ms [M] | Second AB ms [M] | Second BA ms [M] |
| ---: | ---: | ---: | ---: | ---: |
| 128 | 0.082 | 0.077 | 0.078 | 0.084 |
| 256 | 0.406 | 0.410 | 0.422 | 0.412 |
| 512 | 0.971 | 0.991 | 0.990 | 0.994 |

The integrated host sets the threshold at 128 visible rows [S].
The smallest measured win above is at 129 rows [M]. The host also
limits the number of groups times the number of owners to 40 [S].
Older libraries without the new names retain the narrow dispatch.
