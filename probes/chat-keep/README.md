# Kept chat against a full reread

This is an independent L4 [S] test of greedy Instruct output. It runs the
published chat protocol from D-CHAT-KEEP [S] as an external client. It does
not import the state machine or call through the chat mode for the reference.

The reference is a fresh plain `ix generate` of the entire fixed transcript
with the old stop present once. The test sends only the next message to
`ix chat`. Compare the first pick separately through its offset, then all
remaining IDs, lengths, stop reason, USED and reset. An unexpected first
answer fails the test. It cannot silently become the reference context.

## Inputs

All positions and sizes below are settings [S]. Position is zero based.
Width includes the old terminal ID, which is absent from the new message.

| Case | Cursor | Width | Purpose |
|---|---|---|---|
| p31, p32 | 31, 32 | 29, 30 | Short conv ring, synthetic stop in known greedy text |
| p1279, p1280 | 1279, 1280 | 127, 128 | Local KV ring, attention grid change |
| p4095, p4096 | 4095, 4096 | 255, 256 | Global attention block and full chunk |
| p8191, p8192 | 8191, 8192 | 257 | Position scaling and partial last chunk |
| copy | 71 | 30 | Synthetic stop in a repeated span |
| eos, more | 66 | 29 | Natural stop, whole answer and cut answer |

The `more` path reads a single anchor, width 1 [S]. Its cuts after 35, 36
and 39 tokens [S] land after an end-of-message, a role and an end-of-message.
A new turn after a cut must fail without changing state. A reset must allow a
fresh unrelated prompt. The long prompts pad the user text and prefill through
the final end-of-message. The next pick must be EOS. This puts the cursor at a
known boundary, independently of how many tokens a live answer would need.

The short prompt and known picks come from `engine/tests/data`. The code and
EOS fixtures are from the Instruct greedy controls at `5085246` [S], recorded
in the local `p1-instruct-5085246` study [S]. Copy uses only the prefix up to
a unique synthetic stop. Padded prompts are correctness fixtures. These tests
measure neither chat quality nor upstream model agreement.

## Run

From here, `python3 -B -m unittest -v` runs the CPU controls. The counterexample
drops or duplicates the last ID only in the history used for the next pick.
Protocol counts stay correct. Both mutations must fail on the first new ID.

Run GPU checks individually from the repository root under the normal shared
baton, `scripts/budget.sh` and `probes/harness/ixprobe`, with one repetition and
the joint CPU, GPU and memory lease. Allow cooldowns between runs. Examples of
the inner commands for a short case follow. Supply the paths to the Instruct
executable, target and Red Hat weights.

```sh
python3 -B probes/chat-keep/check.py "$IX" "$MODEL" eos reference
python3 -B probes/chat-keep/check.py "$IX" "$MODEL" eos plain --gold "$GOLD"
python3 -B probes/chat-keep/check.py "$IX" "$MODEL" eos copy --gold "$GOLD"
python3 -B probes/chat-keep/check.py "$IX" "$MODEL" eos redhat --gold "$GOLD" --drafter "$DRAFT"
```

Save only the JSON after `RESULT ` from a clean reference run to `$GOLD`.
Pin the build, tables and model for the series. The default room is 16,384
tokens [S]. Repeat with `--exact-room` for the tight limit. A draft mode
selects a policy. Its presence alone does not show that a proposal was made.
These comparisons cover emitted IDs, not internal cache bytes.
