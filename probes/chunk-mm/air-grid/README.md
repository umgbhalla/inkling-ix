# Check compiled prompt attention offline

Run `probes/chunk-mm/air-grid/run.sh` from a checkout with the history
of `8bee834` [S], the pinned Lean toolchain, Xcode, Python and ripgrep.
The script uses the production Metal flags. It needs no weights or GPU
dispatch. The engine has no dependency on this directory.

Apple IR (AIR) sits between Metal source and device code. The point of
this check is to catch changes that a source diff can miss. For example,
the compiler moved part of the key/value address out of a loop.

## What matched

- [Grid.lean](../compact/Grid.lean) covers the index map and job count.
  [check_grid.py](../compact/check_grid.py) checks the host selection,
  template pitches and source against the old kernel. The script also
  requires an unchanged shared header.
- [Address.lean](Address.lean) proves that masking and shifting a group
  ID recovers its head and token. It checks the old inactive-group
  predicate and proves the following address identity modulo 2^32 [S].
  The only removed shift with signed and unsigned no-wrap flags is safe
  because the head is below 8 [S].

~~~text
old       ((row * 8 + head) * 32 + lane)       [S]
compact   (head * 32 + lane) + row * 256       [S]
~~~

- [check.py](check.py) compares the old entry point with both new entry
  points. It expects the exact prologues and 5 [S] cache-index sequences.
  It renames registers, blocks and specialization-local storage and
  compares the remaining instructions in order. The comparison includes
  branches, barriers, pointer types, arithmetic flags, reflected argument
  layouts, shared array sizes, intrinsics, compile options and the reachable
  metadata graph. The template has weak linkage and lacks the old inferred
  `nocapture`, `readonly` and `writeonly` attributes. Those differences
  are allowed. Added or changed access promises in the new signatures fail.
- On Xcode 26.6 [M], Metal 32023.883 [M], both layouts matched over
  732 [M] normalized body lines each, including block labels.
  [Negative tests](test_check.py) rejected 16 [M] altered disassemblies,
  including changed arithmetic, lane selection, barrier scope and argument
  reflection. All address theorems printed only the standard axioms.

## Boundary

The Python recognizer and the connection from Lean expressions to its
patterns are trusted. This comparison assumes well-formed compiler output
and the same host bindings. Harmless compiler changes can also make it
fail. Inspect a mismatch before changing a pattern. This checks neither
final device instructions nor the correctness of the baseline algorithm.
Keep the [hardware comparisons](../compact/README.md), including poisoned
padding, ring wrap and continued generation, as independent evidence.
