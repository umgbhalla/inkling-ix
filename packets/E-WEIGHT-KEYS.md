~~~text
id:         E-WEIGHT-KEYS
track:      T-MODEL
module:     engine/Weights.swift
status:     built
owner:      ix-astra
depends:    none
produces:   Store tensor names relative to the model prefix at load time
ladder:     L4 [S] measured. Preserve checkpoint storage, tensor names and model output.
acceptance: Preserve offsets and shapes for the entire base model and drafter. Check empty and nonempty prefixes, missing names, buffer lifetime, command encoding and load costs.
branch:     pk/E-WEIGHT-KEYS
~~~

## Name resolution

Index tensors by their relative names when parsing the checkpoint.
An unrelated prefix cannot match a later lookup, so skip that entry.
The default base prefix is `model.llm.`. The neural drafter uses
the empty prefix. The mapping and its ownership do not change.

The base file has 1244 tensor records [M]. The index needs 822 [M].
Compared offsets and shapes of all 822 base and 81 drafter tensors [M]
against d298e0e [S]. The synthetic lifetime test covers the default,
nested, absent and empty prefixes. All 12 mappings [M] were released.

## Load and lookup costs

Alternated old and new loaders in one process on the same checkpoints.
Each trial mapped the file and parsed the header. Warm up for 2 pairs
and measure 10 pairs [S]. The lookup loop uses all relative names,
49320 calls per side for the base model and 49977 for the drafter
[M]. The complete offset checksums matched. See the clean
`ixperf-wk-initial2` run [S].

| Model | Old load ms [M] | New load ms [M] | Old lookup ns [M] | New lookup ns [M] |
|---|---:|---:|---:|---:|
| Base | 21.170 | 16.278 | 538.1 | 217.2 |
| Drafter | 1.535 | 1.559 | 533.7 | 443.4 |

These times cover indexing and lookup. They exclude model execution
and the first read of the weight pages. The smaller header cost
increased by 0.024 ms [M] in the paired run.

## Command encoding

Compared separate engine instances with the same Metal library on
the first 64 input tokens [S]. Alternate execution order and omit
the first 2 pairs [S]. Time encoding until the command buffer is
returned, and wall time through completion. Scratch, caches, history,
the generated ids and the last token matched after every step.
Values below are medians of same-input savings in ms [M].

| Input, first host | Width [S] | Encode saving [M] | Wall saving [M] |
|---|---:|---:|---:|
| Chat, new | 1 | 0.752 | 0.657 |
| Chat, old | 2 | 0.673 | 0.606 |
| Chat, new | 2 | 0.617 | 0.458 |
| Prose, old | 4 | 1.111 | 1.158 |
| Code, old | 8 | 1.324 | 1.013 |

The old and new binaries produced identical state files of 36774916
bytes [M] after 151 input tokens [S]. The neural draft check matched
1612800 bytes of hidden state and 2176 bytes of ids and confidence
text [M]. Both 128-token continuations [M] matched the plain decoder.
The unpaired generation rate on code went from 62.0 to 61.4 tokens/s
[M]. These tests establish the lookup and encoding gains. They do not
establish an improvement in pipelined generation throughput.
