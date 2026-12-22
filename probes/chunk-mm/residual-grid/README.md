# Does batching residual work pay for itself?

**Keep the production dispatch.** One group per token removed CPU
encoding work. The paired wall time for full chunks was higher in both
orders. The GPU result changed sign. The measurements do not establish a fixed slowdown.

This [candidate](candidate.diff) runs only in a temporary copy of
`87faa94` [S]. It changes the host dispatch for `attn_res` and
`attn_res_norm` from 128 [S] active positions up when the pipeline allows
768 threads [S]. It uses the first active position as the base, advances
residual input and output by the scratch stride and keeps weights and gain
shared. The original kernels remain available. No engine flags are needed.

## Comparison on Hyperion

The [log](results.txt) includes both library orders. We changed the order
of widths in the encoding test as well. The shared host falls back to the
old dispatch when the library lacks the new entry points. Deltas below are
candidate minus old in ms per complete chunk, adjusted for argument order.
Negative means faster.

| Test | Original first [M] | Candidate first [M] |
|---|---:|---:|
| Thread CPU, encoding only, 128 tokens [S] | -7.492 [M] | -7.160 [M] |
| Thread CPU, encoding only, 256 tokens [S] | -14.709 [M] | -14.475 [M] |
| Submitted step, GPU, 256 tokens [S] | -7.465 [M] | +6.449 [M] |
| Submitted step, wall, 256 tokens [S] | +35.429 [M] | +64.401 [M] |

[encode.swift](../encode.swift) measures the encoding thread with no
submission, 9 [M] timed pairs per width. [steps.swift](../steps.swift)
encodes, submits and waits for each step, alternating the order. Its
comparison after each pair covers keys, values, scratch, convolution
history, generated IDs and token state. Per library order, the prompt had
1,549 tokens in 7 chunks [M], with the first 2 [S] as warm-up and the last
13-token [M] tail for correctness, leaving 4 timed pairs [M]. The prompt
crosses the local ring wrap. Wall-time spread is large. A serialized
step comparison says little about a fully pipelined CLI.

Additional checks used deterministic input IDs `(97 + 593*i) % 200058`
[S]. The widths immediately below, at and above the threshold matched.
The short verifier also matched at widths 8 and 29 [M]. Independent
serial-versus-chunk execution matched through ring wrap and the following
token. The latter run had competing CPU load and is used only for its
byte checks. This is measured regression coverage against the previous
GPU path. There is no general CPU equivalence claim.

## Reproduce

Set `MODEL` to the official Base safetensors file. Use a Python
environment with `tokenizers`. The build extracts only the pinned sources,
applies the patch in scratch and checks the resulting source hashes.
The rebuilt Metal libraries matched the ones used in the experiment
byte for byte. The build may print the existing warning for shared
`zS`, written by thread zero before the group barrier. The commands below
use [S] parameters and run from the repository root.

~~~bash
(
set -euo pipefail
d=probes/chunk-mm/residual-grid
t=$(mktemp -d)
trap 'rm -rf "$t"' EXIT
export IX_HEAD_TABLE="$PWD/engine/build/head_table"
"$d/build.sh" "$t"
git show 8bee834:README.md > "$t/prompt"
TOKENIZERS_PARALLELISM=false python3 - "$MODEL" "$t/prompt" > "$t/ids" <<'PY'
from pathlib import Path
from tokenizers import Tokenizer
import sys

model, text = map(Path, sys.argv[1:])
tokenizer = Tokenizer.from_file(str(model.with_name("tokenizer.json")))
print(*tokenizer.encode(text.read_text(), add_special_tokens=False).ids[:1549])
PY
probe=probes/harness/ixprobe
a="$t/old/ix.metallib"
b="$t/test/ix.metallib"
for order in old-first test-first; do
    widths=(8 29 128 256)
    if [[ "$order" = test-first ]]; then
        widths=(256 128 29 8)
        a="$t/test/ix.metallib"
        b="$t/old/ix.metallib"
    fi
    "$probe" "encode-$order-$$" --lease cpu,gpu,mem --repeat 1 -- \
        taskpolicy -b nice -n 19 "$t/encode" "$MODEL" "$t/ids" "$a" "$b" 9 "${widths[@]}"
    "$probe" "steps-$order-$$" --lease cpu,gpu,mem --repeat 1 -- \
        "$t/steps" --prompt "$MODEL" "$t/ids" 256 "$a" "$b"
    cat probes/results/clean/{encode,steps}-"$order-$$"/run-1.{meta,out}
done
)
~~~
