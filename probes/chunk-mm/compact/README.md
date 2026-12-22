# Compact prompt attention

The [engine change](../../../packets/E-LONG-GRID.md) assigns each
(token, KV head) pair to a group. Its two layouts share an arithmetic
body. Only the quotient and remainder used to recover the pair differ.
The [production comparison](results.txt) records both run orders.

## What each check establishes

- [Grid.lean](Grid.lean) proves inverse index maps, query-head ownership,
  and that the group IDs fit at the current chunk limit. `optimal` shows
  that any list covering the same jobs needs at least 8 [S] groups per
  token if a group owns at most one job. The compact layout attains the
  bound. The proof gives no lower bound on time or memory transactions.
- [check_grid.py](check_grid.py) compares the Swift grid choice and Metal
  template instantiations with the widths emitted by Lean. It checks the
  kernel body against the [corresponding reference](../air-grid/README.md) and rejects deliberately
  altered fixtures. This text comparison can reject harmless refactors.
  It does not check the semantics of Swift, Metal or the compiler.
- [pair.swift](pair.swift) compares every score and output byte including
  poisoned padding in synthetic local and global cases. It times in ABBA
  order and reports the median percentage of paired changes.
- [attention_grid.swift](../../../engine/tests/attention_grid.swift) checks
  the routing boundary and compares chunks to individual tokens, including
  a long chunk through ring wrap. [steps.swift](../steps.swift) compares
  scratch, cache, convolution history and picks between the two libraries.
- [cli.sh](cli.sh) runs complete, separate processes in both orders. Only
  after each pair exits does it compare generated IDs. A dirty result is
  evidence for correctness only when both processes and the comparison
  succeed. Exclude its times.

## Reproduce

Run on the target Mac from the repository root. Use the pinned Lean
toolchain, Xcode and a checkout containing the baseline commit. Set
`MODEL` to the official Base safetensors **file**. `IDS` is a whitespace
separated token file with at least 1,024 [S] IDs for this example.
Use the same head table for both libraries. Omit `IX_HEAD_TABLE` to
exercise full scoring instead. All arguments and sizes below are [S].

~~~bash
(
set -eu
d=probes/chunk-mm/compact
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
export IX_HEAD_TABLE="$PWD/engine/build/head_table"
"$d/build.sh" "$t"
a="$t/base/ix.metallib"
b="$t/compact/ix.metallib"
probe=probes/harness/ixprobe
"$probe" "pair-$$" --lease gpu --repeat 1 -- "$t/pair" "$a" "$b"
"$probe" "grid-$$" --lease gpu,mem --repeat 1 -- "$t/attention_grid" "$MODEL" "$b" "$a"
"$probe" "steps-$$" --lease gpu,mem --repeat 1 -- "$t/steps" --prompt "$MODEL" "$IDS" 256 "$a" "$b"
IX_DRAFT=0 IX_CHUNK=256 "$d/cli.sh" "cli-$$" "$t/base" "$t/compact" "$MODEL" "$IDS"
)
~~~

The build uses the same Swift host for both libraries. The baseline library
uses the original grid with the same arithmetic as the selected version.
The host takes its fallback path when that library is loaded. The
recorded CLI comparison also rebuilt the **old host** from `8bee834` [S].
The real text came from that revision's README, tokenized without special
tokens and truncated to 1,549 [S] IDs. Inspect the `.meta` and `.out`
files under `probes/results/clean` for each fresh label. The directory name
alone does not indicate that the harness accepted a timing.
