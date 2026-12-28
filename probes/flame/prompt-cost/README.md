# Prompt kernel costs

The profile measures full prompt steps of 256 tokens starting at 0,
4608 and 9728 in the same 10000-token prompt [S]. These are non-final
steps with no head or drafter. It reads all intervening tokens. The
exact and matrix modes can choose different experts.

## Commands

Use main at `99a8fd7` [S] with the matching Instruct Metal library.
Build from the repository root [S]

```sh
bash probes/flame/prompt-cost/build.sh
```

The GPU coordinator sets `MODEL` to the Instruct weights and `PROMPT` to
the saved long prompt. From main run [S]

```sh
bash probes/flame/prompt-cost/pair.sh "$PROMPT"
```

Reduce receipts with the same model file from the main checkout [S].

```sh
python3 -B probes/flame/prompt-cost/report.py --model "$MODEL" > probes/flame/prompt-cost/build/costs.csv
```

## Reading the table

- The normal GPU step runs with the original barriers. For a second
  pass over the same inputs, restore convolution history. The local KV
  ring holds the whole window plus one full step. Both local and global
  keys and values for this step are rewritten before attention. Check
  the resulting history against the normal step.
- For the second pass, place a timestamp at each encoder boundary and
  split the encoder when the kernel name changes. Each counter buffer
  holds up to 2048 pairs of timestamps [S]. Consecutive calls to
  the same kernel may share an encoder. Rebind the FP8 table on every
  expert encoder. This removes overlap between different kernels and
  introduces overhead. The ordinary step time measures the intact
  schedule. The split time and kernel times locate costs.
- The profiler gives every visit its own grid and tile records. The
  report checks that every token and slot occurs exactly once. It
  counts weights per scheduled tile, active writes, distinct input
  rows per dispatch, padded metadata reads for wide kernels and grid
  records. Matrix and exact profiles each supply their own route counts.
- The byte ledger charges logical footprints with the conventions in
  [the dispatch ledger](../bytes/README.md). KV bytes in that total
  count the union of rows within a dispatch. The final column separately
  counts KV requests across groups, including partial matrix blocks.
  The matrix path avoids the exact path's score buffer writes and reads.
  Neither column measures physical memory traffic.
- The floor divides logical bytes by 510 GB/s [E]. Rows are ranked
  by measured kernel time minus that floor. The gap includes encoder
  overhead, repeated loads, computation and memory effects. It does
  not predict a realizable speedup. Inspect the clean flag before using
  a timing. The step time repeats on each row. Do not sum that column.

## Results on main

[The per-kernel table](costs.csv) has 28 rows per step [M]. Each mode
ran once. Both receipts have `clean=0` due to other CPU work. Use these
observations to select follow-up experiments. A speed claim still needs
clean paired runs. The history checks passed at all sampled steps.

| Position [S] | Normal exact ms [M] | Normal matrix ms [M] | Exact attention ms [M] | Matrix attention ms [M] | Matrix logical GB [E] | Matrix floor ms [E] |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 332.12 | 331.38 | 11.54 | 6.41 | 73.25 | 143.63 |
| 4608 | 422.95 | 331.20 | 120.30 | 28.12 | 75.58 | 148.19 |
| 9728 | 507.27 | 352.13 | 182.33 | 40.88 | 77.08 | 151.14 |

At every position the largest remaining gaps in the matrix profile
are the wide NVFP4 expert and dense prompt kernels. At position 9728
the top five are as follows [S].

| Kernel | Split ms [M] | Logical GB [E] | Floor ms [E] | Gap ms [E] |
| --- | ---: | ---: | ---: | ---: |
| rowpair_nvfp4_16 | 133.32 | 25.45 | 49.89 | 83.43 |
| gemm_prompt32 | 69.26 | 3.83 | 7.51 | 61.76 |
| attention_matrix | 40.88 | 2.20 | 4.31 | 36.57 |
| rowpair_nvfp4_8 | 20.55 | 4.95 | 9.70 | 10.85 |
| query_chunk | 11.64 | 1.53 | 3.00 | 8.64 |

The KV request estimate for that step falls from 125.63 GB to 47.25 GB
[E] before cache reuse. In the other direction, `controller_up` is
dispatched separately per token and the logical total counts its shared
weights for every dispatch. Its 15.14 ms [M] comes in below the nominal
29.77 ms floor [E].
