# Prompt kernel costs

The profile measures full prompt steps of 256 tokens starting at 0,
4608 and 9728 in the same 10000-token prompt [S]. These are non-final
steps with no head or drafter. It reads all intervening tokens. The
exact and matrix modes can choose different experts.

## Commands

Build from the matrix-prompt checkout at `862f8b6` [S] with the matching
Instruct Metal library. The lab source and output are in the main
checkout. From the matrix checkout run [S]

```sh
bash ../inkling-ix/probes/flame/prompt-cost/build.sh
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
  split the encoder when the kernel name changes. Consecutive calls to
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
