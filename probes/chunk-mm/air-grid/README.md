# Check compiled prompt attention offline

Run `probes/chunk-mm/air-grid/run.sh` from the repository root with
Xcode, Python, ripgrep and the pinned Lean toolchain. Pass an absolute
path to a different checkout's `engine/` to check that version too.
The script compiles with the production Metal flags. It needs no model
or GPU dispatch. Nothing here runs during inference.

Apple IR (AIR) sits between Metal source and device code. A source diff
can miss an address rewrite. For example, in this kernel the compiler
moved part of the key/value address out of a loop.

## Compare schedules under the same arithmetic

Each invocation checks the [original grid change](../../../packets/E-LONG-GRID.md)
and the current checkout independently. Keep the history of the listed
revisions available. Each comparison includes the actual host source,
the shared header and both compiled entry points.

| Pair | Reference [S] | Candidate [S] |
|---|---|---|
| Historical | Original pitch at `ce37c52` | Both specializations at `35f0b0f` |
| Current, original header | Original pitch at `ce37c52` | Working tree |
| Current, explicit FMA header | `a2fc44a` with only the `ce37c52..35f0b0f` pitch patch reversed | Working tree |

[reference.sh](../compact/reference.sh) accepts only reviewed headers.
For the explicit fused multiply-add (FMA) reference it requires an exact
reverse patch and checks the reconstructed source hash before compiling.
The new comparison never identifies an optionally fused multiply and add
with a required FMA. [Hardware measurements](rounding.md) address that
separate rounding change.

## What matched

- [Grid.lean](../compact/Grid.lean) covers the index map and job count.
  [check_grid.py](../compact/check_grid.py) checks the host selection,
  template pitches and complete kernel body against the reference.
- [Address.lean](Address.lean) proves that masking and shifting a group
  ID recovers its head and token. It checks the old inactive-group
  predicate and proves the following address identity modulo 2^32 [S].
  The only removed shift with signed and unsigned no-wrap flags is safe
  because the head is below 8 [S].

~~~text
old       ((row * 8 + head) * 32 + lane)       [S]
compact   (head * 32 + lane) + row * 256       [S]
~~~

- [check.py](check.py) expects the exact prologues and 5 [S] cache-index
  sequences. It renames registers, blocks and specialization-local storage
  and compares the remaining instructions in order. This includes branches,
  barriers, pointer types, arithmetic flags, reflected argument layouts,
  shared array sizes, intrinsics, compile options and the reachable metadata
  graph. The template has weak linkage and lacks the old inferred
  `nocapture`, `readonly` and `writeonly` attributes. Those differences
  are allowed. Changes to the new pointer promises fail. Function attribute
  IDs are local to each compilation. The referenced declaration must be
  convergent, and both the IDs and the declarations must agree within a pair.
- On Xcode 26.6 [M], Metal 32023.883 [M], both layouts under each
  arithmetic contract matched over 732 [M] normalized body lines each,
  including block labels. [Negative tests](test_check.py) rejected 18 [M]
  mutations per comparison, including changed fusion, lane selection,
  barrier scope, function attributes and argument reflection.
  All address theorems printed only the standard axioms.

## Boundary

The Python recognizer and the connection from Lean expressions to its
patterns are trusted. This comparison assumes well-formed compiler output
and the same host bindings. Harmless compiler changes can also make it
fail. Inspect a mismatch before changing a pattern. This checks neither
final device instructions nor the correctness of the baseline algorithm.
Keep the [hardware comparisons](../compact/README.md), including poisoned
padding, ring wrap and continued generation, as independent evidence.
