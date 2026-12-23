# Does a second turn match a full reread?

**All 33 first picks and all 792 answer tokens, including those picks,
matched [M].** A separate test program ran the greedy Instruct
[writer](../../engine/Writer.swift) at `07ed3fc` on an M4 Max [S].
The serving engine does no extra checking.

The cursor is the index of the preceding stop token. The next read
includes that token. For each case, compare plain decoding, copy alone
and Red Hat DFlash2 plus copy against a fresh plain read. Each comparison
requires all 24 answer tokens [S] and the active cache contents to match.

| Cursor [S] | Read width [S] | Case | Passed [M] |
|---:|---:|---|---:|
| 31, 32 | 29, 30 | Convolution ring | 6/6 |
| 66 | 29 | Natural stop, with and without cuts | 6/6 |
| 71 | 30 | Stop inside a copied span | 3/3 |
| 1,279, 1,280 | 127, 128 | Local key and value ring | 6/6 |
| 4,095, 4,096 | 255, 256 | Global attention block | 6/6 |
| 8,191, 8,192 | 257 | Position scaling and partial prompt chunk | 6/6 |

Each `more` after a cut resumed from a single token. Long cases use
padding to place the stop. The fresh run had just enough room. Retained
runs had room for 16,384 tokens [S].

After the new prompt and again after the answer, all 198 target digests
matched [M]. They cover all committed global keys and values, up to 1,023
local predecessors and up to 3 convolution predecessors [S]. Once the
drafter caught up, all 11 draft cache digests, 77 next guesses and 77
confidence bit patterns matched [M]. Unused rows may differ.

Both broken builds failed [M]. Keeping output past the stop gave a used
length of 75 instead of 72 [M]. Skipping the stop gave the right first
5 tokens, then a different sixth token [M].

These results cover the cases above. The later release at `5af9323` [S]
passed separate [chat tests](../../engine/tests/chat.py) [M].

The local test source is `pk/D-CHAT-CHECK` at `cf56669d` [S]. From
`inkling-ix-perf/ix-astra-chat-check`, recheck the saved matrix with
`python3 -B src/states_report.py --require-all`.
