# D-CHAT-KEEP: chat that keeps its caches between turns

Merged into main. Reviewed by ix-astra. [M] measured, [S] from a source, [E] estimated.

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
| Drafter keys and values, ring 4,096 for a window of 2,048 (the drafter by incoai) or 1,024 (RedHatAI) | about 2,000 tokens, speed only | mostly |

So it needs one copy at the start of each answer: local rings 210 MB and conv inputs 57 MB, about 1 ms of memory time [E].
Then reread the answer without its thinking. The same copy would give "try again" and "edit my question".
**Not in the first build.**

## What must hold

> Turn 2 on kept caches prints the tokens that a full reread of the same ids prints, whatever the drafter did in turn 1.

Proved on the model of DraftLoop: `IxSpec.Turns.next_turn`, no `sorry`, standard axioms only. The new part is `good_after_stop`: the stop token
may fall inside a checked step, or have single steps behind it, and those extra rows do no harm if there are at most 29.
Today there are at most 28 behind the stop token in a checked step, and 2 behind single steps.
It inherits the assumptions of DraftLoop, above all that a step over many tokens equals single steps (tested, not proved).

**What the proof does not say.** It gives equality for some number of steps, from the same given first pick. It does not cover how the
program finds that first pick, where it cuts at the stop token or at COUNT, whether the ids have the shape of the official template, or
an index that is off by one in the code. Those are tests: the first pick of turn 2 on its own, then the same number of tokens on both sides.

**The caches are not equal byte for byte.** Rows that nobody reads may differ. Compare tokens, and the rows inside each window.

## What the engine must take care of

**The cursor `p` is the index of the last token of the answer**, normally the stop token. Rows `[0, p)` are done. Token `p` may have run already or not:
it is run again, once, as the first token of the next step. The order between two turns:

1. **Wait** for all running steps. **Drop** the steps encoded ahead: they belong to old positions.
2. **Cut the text** after token `p`. A checked step may have written more. Rebuild the copy drafter from the cut text, with its index of
   earlier places, not only its list of tokens.
3. **Drafter ahead of the text:** `ready = min(ready, p)`. Single steps behind the stop token can push it past `p`.
4. **Drafter behind the text:** read its features `[ready, p)` now. They live in a ring of 512, and turn 2 writes up to 256 rows per step.
5. **Check the room:** `p + 1 + new + COUNT <= room`. Otherwise COUNT is cut, or the turn is refused.
6. **Feed** token `p` and the new ids from position `p`. Set `text.prompt` to the start of the new answer.

**An answer cut by COUNT is not a turn.** It can end between two messages, inside a tool call or inside a character. Adding end tokens
would write a text that the official template never writes: in one saved answer, two of three cuts gave a double end or a header
without a kind [M, ix-astra]. So the engine says `count`, and then accepts only `more` or `reset`.

**The model stays in memory** while a chat is open, about 20 GB, also while you type.

**Room is fixed at the start.** 16,384 tokens cost 0.54 GB of global rows [E], and prompt steps keep their 256 tokens [E].

3, 4 and the copy drafter cost only speed. The rest can change tokens.

## Protocol

`ix chat MODEL.safetensors ROOM STOP`: ROOM is the most tokens in one chat, STOP the id that ends an answer (200006). One command per line on stdin, ids in decimal.
Every line on stdout is flushed at once. Speed goes to stderr.

| stdin | Meaning | Allowed |
|---|---|---|
| `turn COUNT ID ID ...` | new ids, then at most COUNT tokens of answer. In the first turn: the whole prompt. Later: only the new message. The engine keeps the stop token, do not send it | at the start, after `stop`, after `reset` |
| `more COUNT` | go on with an answer that was cut, as if it had not been | after `count` |
| `reset` | forget the chat | always |
| `reset SEED` | the same, and draw from this seed from now on. Plain `reset` keeps the seed, so the same questions get the same answers | with `--temp` above 0 |

| stdout | Meaning |
|---|---|
| `ready ROOM` | after the start and after `reset` |
| `+ ID ID ...` | the next tokens of the answer, final. Zero or more lines. The stop token is included |
| `done stop USED` | the answer ended with the stop token. USED: tokens in the chat so far |
| `done count USED` | cut by COUNT: `more` or `reset` |
| `done room USED` | the chat is full: only `reset`. Also if the stop token took the last place |
| `error TEXT` | the command was refused and nothing changed |

Each command gets exactly one `ready`, `done` or `error`. End of stdin ends the program with status 0.

```text
> turn 512 200002 200004 ... 200010
< + 200001 200008 3872
< + 1044 200010 ... 200006
< done stop 187
> turn 512 200000 200004 5159 200010
```

## Smallest build

- `Writer.swift`: the decode loop of `generate`, moved out of main.swift so that both modes run the same code. `main.swift`: the mode `chat`.
- `Drafter.swift`: one function for steps 3 and 4.
- `ix.py --chat` without a question (ix-opus): keeps the process open, and sends the ids of each new message only.
- No new kernel. About 100 lines [E].

Gain: the wait before each answer. With 3,000 tokens of history, a reread at 636 tokens/s takes 4.7 s. Reading only 50 new tokens takes about 0.1 to 0.2 s [E].
Writing speed does not change.

## Tests

| Test | Passes if |
|---|---|
| 5 chats of 3 turns, kept against reread, drafter on and off | same tokens in every turn |
| Cursor at 31/32, 1,279/1,280, 4,095/4,096 and 8,191/8,192; new ids with the stop token 1, 29, 30, 127, 128, 255, 256, 257 | same first pick, same tokens, same rows inside every window |
| Stop token first, in the middle and last in a checked step, and behind single steps | same |
| Answer cut by COUNT, then `more` | same as an answer that was not cut |
| Drafter after turn 2 | same guesses and confidence as after a reread |
| Room of 16,384 against a room that just fits | same tokens |
| Cursor off by one, or steps encoded ahead not dropped, on purpose | a test fails |
| scripts/gate.sh | as before |

**If a token differs:** first look for a wrong index: the cursor, or a slice of the new ids counted from the wrong start. Then the steps between two turns. Only then doubt "many tokens equal single steps". The branch is not merged with an open difference.

## Results [M]

Each turn of a chat of 3 turns, against a new process that rereads the whole text in a room that just fits:

| Chat | Tokens at the end | Drafting | |
|---|---:|---|---|
| short | 310 | RedHatAI, copy only, plain | same tokens |
| copy: up to 105 guesses per turn kept from copying | 924 | RedHatAI, copy only | same tokens |
| wrap: past 1,280 | 1,513 | RedHatAI, copy only, plain | same tokens |
| far: past 4,096 | 4,289 | RedHatAI | same tokens |

- Written in pieces with `more`: the same tokens in all of them.
- Two builds broken on purpose, one skips the stop token, one keeps tokens past it: both fail the test.
- Reading before turn 2 of the far chat took 0.29 s. Its first turn read 4,016 tokens in 7.6 s. Single runs, on a warm Mac.
- In a room of 16,384 tokens, prompts still run 256 at a time.
- The [independent cache checks](../probes/chat-keep/RESULTS.md) matched all 792 second-turn tokens, 198 active target digests and 77 draft confidence bit patterns [M].
- At `5af9323` [S], the full gate passed 12 checks on Instruct and 11 on Base [M]. The installed Instruct build also completed a chat through `ix.py` [M].

## Not known

- Whether the model was trained with old thinking kept. The template allows it. We have not compared the quality of both.
- Whether the room size could matter on other texts. In the chats above, 8,192 and a room that just fits gave the same tokens.
