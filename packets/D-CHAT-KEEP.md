# D-CHAT-KEEP: chat that keeps its caches between turns

Status: design only. No engine edits before the user picks it. [M] measured, [S] from a source, [E] estimated.

## Answer

**Keep the thinking, and turn 2 is a pure append. No rewind, no copy.** Turn 2 feeds the stop token and the new question
on top of the caches that are already there.

- The official template ([chat_template.jinja](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja)) does not drop old thinking.
  It prints `reasoning_content` whenever the caller passes it [S]. The effort line is printed once, at the start, and never moves [S].
- In a made-up 6-message chat, every shorter version was an exact prefix of the longer one, token for token [M].
- Real answers, split into thinking and text, rendered and tokenised again: 17 of 18 gave the same tokens [M]. The 18th has a tool call,
  which the check did not pass on. Still, **keep the ids and never tokenise an old answer again**: then this cannot matter.
- The model card says nothing about dropping old thinking [S].

Price: thinking stays in the text. In those 18 answers it had 16 tokens in the median and 201 at most [M]. Harder questions will have more.

## If somebody wants old thinking dropped

Then the text changes at the start of the last answer, and we must go back over all of it, thinking and answer.

| Cache | Can go back | Enough? |
|---|---|---|
| Global keys and values, 8 visits | any distance, rows are never overwritten | yes |
| Local keys and values, ring 1,280 for a window of 1,023 | 257 tokens | only after short answers |
| Conv inputs, ring 32, reads 3 back | 29 tokens. A prompt step of more than 29 tokens saves only its last 4 rows | no |
| Drafter keys and values, ring 4,096 for a window of 2,048 | about 2,000 tokens, speed only | mostly |

So it needs one copy at the start of each answer: local rings 210 MB and conv inputs 57 MB, about 1 ms of memory time [E].
Then reread the answer without its thinking. The same copy would give "try again" and "edit my question".
**Not in the first build.**

## What must hold

> Turn 2 on kept caches prints the tokens that a full reread of the same ids prints, whatever the drafter did in turn 1.

Proved on the model of DraftLoop: `IxSpec.Turns.next_turn`, no `sorry`, standard axioms only. The new part is `good_after_stop`: the stop token
may fall inside a checked step, or have single steps behind it, and those extra rows do no harm if there are at most 29.
Today there are at most 28 behind a checked step and 2 behind single steps.
It inherits the assumptions of DraftLoop, above all that a step over many tokens equals single steps (tested, not proved).

**The caches are not equal byte for byte.** Rows that nobody reads may differ. Compare tokens, and the rows inside each window.

## What the engine must take care of

1. **Drafter ahead of the text.** Single steps behind the stop token can make the drafter read tokens that are then thrown away. Set `ready = min(ready, kept)`.
2. **Drafter behind the text.** Its features live in a ring of 512. Read the pending ones before turn 2 writes up to 256 new rows. This is the ring bug again.
3. **Steps encoded ahead** belong to old positions. Drop them, and wait for all running steps, before turn 2.
4. **Cut the text at the stop token.** A checked step may have written more. The stop token itself is the first token of turn 2.
5. **Answer cut by COUNT:** add end-of-message and stop, so the next turn has the usual shape.
6. **Copy drafting:** set `text.prompt` to the start of each new answer.
7. **Room is fixed at the start.** 16,384 tokens cost 0.54 GB of global rows [E], and prompt steps keep their 256 tokens [E]. When it is full, say so and stop.

1, 2 and 6 cost only speed. 3, 4 and 5 can change tokens.

## Smallest build

- `main.swift`: a mode `chat`. The body of `generate` becomes a function that takes new ids and returns an answer. Each line on stdin is one turn, each line on stdout one answer.
- `Drafter.swift`: one function for points 1 and 2.
- `ix.py --chat` without a question: keeps the process open, and sends the ids of each new message only.
- No new kernel. About 100 lines [E].

Gain: the wait before each answer. With 3,000 tokens of history, a reread at 636 tokens/s takes 4.7 s. Reading only 50 new tokens takes about 0.1 to 0.2 s [E].
Writing speed does not change.

## Tests

| Test | Passes if |
|---|---|
| 5 chats of 3 turns, kept against reread, drafter on and off | same tokens in every turn |
| New question of 1, 30 and 300 tokens; text past 1,280 and past 4,096 | same tokens, same rows inside every window |
| Stop token first, in the middle and last in a checked step, and behind single steps | same |
| Answer cut by COUNT | same as a reread of the closed text |
| Drafter after turn 2 | same guesses and confidence as after a reread |
| Room of 16,384 against a room that just fits | same tokens |
| Leave out point 3 or 4 on purpose | a test fails |
| scripts/gate.sh | as before |

**Stop:** if one token differs and the cause is not one of the seven points, the assumption "many tokens equal single steps" is broken. Then fix that first.

## Not known

- Whether the model was trained with old thinking kept. The template allows it. We have not compared the quality of both.
- Whether anything outside attention depends on the room. The gate always uses one size, so the test above is needed.
