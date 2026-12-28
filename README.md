# inkling-ix

A from-scratch engine that runs one model on one computer: [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base), Base and Instruct, on an Apple M4 Max with 64 GB.
It uses the official weights, is written in Swift and Metal, and proves its main shortcuts in Lean 4.

**Status:** works end to end. It picks the most likely token, or draws one with `--temp` and `--seed`. Built and tested on this one Mac only.

## Results

**The engine itself writes about 76 tokens/s on short text, whatever the text is about** (the table was measured before the last gains, at about 72). On top of that, a small draft model guesses the next tokens and one step checks them all.
A step with guesses takes about 2 to 2.6 times as long as a plain one, so it pays off when enough guesses are right. How many are right depends on the text: math is easier to guess than an essay, so more tokens come out per step.

| | Without guessing | With guessing or sharing | llama.cpp, same Mac |
|---|---:|---:|---:|
| **Instruct**, average over 24 kinds of text | about 72 tokens/s | **115 to 119** | not measured |
| **Instruct**, easiest kind to guess (math in Telugu) | the same | **160 to 162** | not measured |
| **Instruct**, hardest kind to guess (humanities) | the same | **92 to 95** | not measured |
| **Base**, short text | **73** | 81 to 166 if the text repeats itself | 42.6 |
| **Base**, 8 texts at once, in total | | **235** | not measured |
| **Base**, reading a 1,208-token prompt | 49 one by one | **636** | 360 |

- **No visible accuracy loss on Base:** −0.0030 ± 0.0064 nats against a slow CPU reference, on 1,600 tokens.
- **Same text with or without guessing**, in every check so far.
- **Long prompts:** 10,000 tokens take 12.0 s of GPU time, 17.2 s before prompts moved to the matrix units.
- Instruct rows: up to 256 tokens per answer at temperature 0, without and with long thinking. [All 24 kinds, and the state of the Mac](probes/categories/RESULTS.md).
- With a temperature, drawn tokens are harder to guess: 117 tokens/s at 0, 109 at 0.7 and 110 at 1 on the same questions. The engine itself is only 0.4% slower per step.
- Sometimes macOS lowers the GPU clock for a while and everything runs slower. [What is known](probes/results/GPU-SLOW-PHASES.md). Such runs are left out.
- llama.cpp used slightly different weights (8-bit attention and output head).

All numbers here are measured on this Mac, unless marked [E] for estimated.

## Quick start

You need Xcode's Metal compiler, [uv](https://docs.astral.sh/uv/), and the model folder from Hugging Face (19.5 GB).

**Ask questions (Instruct)**, with the [drafter by RedHatAI](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2). The setup takes about 3 minutes:

```sh
CHAT=/path/to/Inkling-2-Mini; DRAFTER=/path/to/RedHatAI-DFlash2/model.safetensors

bash engine/setup_instruct.sh $CHAT $DRAFTER
IX_DRAFTER=$DRAFTER uv run --with tokenizers==0.23.1 python engine/ix.py --chat $CHAT "How does a hash map handle collisions?"
```

Leave the question out to open a conversation. The engine then stays open and reads only each new message, so later answers start sooner. It holds about 21 GB of memory while it is open.
By default `ix` takes the most likely token. `--temp 1` draws tokens instead, lower values vary less, and `--seed 1` makes an answer repeatable.
The Instruct files set [temperature 1.0](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/generation_config.json) and name no top-p, top-k or min-p. HF Transformers then adds [its own default, top-k 50](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/generation/configuration_utils.py#L618). `ix` draws from the whole vocabulary.

**Chat in a window**, with saved chats, `--continue`, stopping and a debug view: [cli/](cli/README.md).

```sh
cli/ix-chat --model $CHAT --drafter $DRAFTER    # the paths are remembered. Needs Node 24
```

**Code with [OpenCode](https://opencode.ai)** on this engine. Copy [cli/opencode.json](cli/opencode.json) into your project, start the server, then run `opencode` there:

```sh
IX_DRAFTER=$DRAFTER uv run --with tokenizers==0.23.1 python cli/serve.py --model $CHAT --build engine/build-instruct
```

**Add `--effort 0.2` for small coding tasks.** In [our runs](probes/adapters/README.md) it wrote 80% fewer tokens than the default 0.9 and passed 139 of 140 checks. A LoRA adapter for OpenCode saved less.

The server speaks the OpenAI chat protocol with tools and thinking, for one user on this Mac. It keeps the last chat, so each step reads only what is new. The first read of a session is about 7,200 tokens. Tested with OpenCode 2.6.6.

**Continue a text (Base):**

```sh
MODEL=/path/to/Inkling-2-Mini-Base

bash engine/build.sh
uv run --with numpy python engine/build_head.py $MODEL/model-00001-of-00001.safetensors    # once: fast output head
python3 engine/build_packed.py $MODEL/model-00001-of-00001.safetensors                     # once: 12-bit weights
uv run --with tokenizers==0.23.1 python engine/ix.py $MODEL "The lighthouse keeper" 64
```

Settings, several texts at once and other commands: [engine/README.md](engine/README.md).

## How it gets fast

For every token, the GPU has to read about 4.5 GB of weights. At about 500 GB/s that allows roughly 111 tokens/s at best [E].
Going faster means reading less, or sharing one read between several tokens.

| Shortcut | What it does |
|---|---|
| **Guess ahead** | A small model guesses 7 tokens. The big model checks them in one job and keeps only those it would have picked itself |
| **Share experts** | Tokens that need the same expert share one read of its weights |
| **Small output head** | A 5-bit table rules out almost all of the 200,058 possible tokens. In the median only 5 are read in full |
| **12-bit weights** | Dense weights packed without loss, 1.29 → 1.03 GB |
| **One order of additions** | Plain tokens and checked guesses add up in the same order, so they give the same bits and can be compared |
| **Matrix units for prompts** | Attention over a prompt runs on the GPU's matrix units, in its own order of additions. `IX_EXACT=1` goes back to the one order for everything |

One real round of guessing, on Python code:

```text
drafter    3.3 ms   guesses     )    newline   3 spaces    [     '     (     '
big model 33.7 ms   checks      ✓       ✓         ✓        ✓     ✓     ✓     ✗  picks () instead
                    ──────────────────────────────────────────────────────────────────────────────
result    37.6 ms   7 new tokens: 6 kept guesses + its own pick.   Plain writing: about 98 ms [E]
```

This was a good round. The [full picture](docs/HOW-IT-WORKS.md#one-real-round-as-the-gpu-ran-it) shows what the GPU does inside it.

## What Lean does here

107 theorems and lemmas, no `sorry`.

- **Allows shortcuts:** bad guesses can never change the text, and a skipped output token could not have won, also when tokens are drawn with noise. With `IX_EXACT=1`, a chat that keeps what it has read writes the same text as one that rereads everything. All this holds under assumptions that are written down and tested.
- **Shows limits before we build:** a time model of one guessing round caps what each idea can gain. The arithmetic is proved, the timings in it are measured.
- **Found a real bug** that no test had hit.

**Not proved:** the Swift and Metal code itself. The proofs are about models of it, written by hand. Tests make the link. Details: [docs/PROOFS.md](docs/PROOFS.md).

## Accuracy

The same 1,600 tokens on Base, scored by the engine and by the slow CPU reference in [ref/](ref/README.md):

| Compared with the engine | Loss difference | Same top token |
|---|---:|---:|
| CPU reference | −0.0030 ± 0.0064 | 94.2% |
| Our own engine, adding in another order | −0.0039 ± 0.0066 | 94.1% |

The engine is as far from the reference as from itself with another valid order of additions.
This was one text, read in the exact order. The reference has not been compared with another implementation.

On Instruct, 11 chat prompts with 9,481 predictions:

| Compared with the CPU reference | Loss difference | Same top token |
|---|---:|---:|
| Prompts on the matrix units (default) | −0.013 ± 0.035 | 83.7% |
| Prompts in the exact order | −0.097 ± 0.040 | 83.0% |

A lower loss is better. The default is as close to the reference as the exact order, but the exact order scores better than both here, and we do not know why. [Full result](probes/results/LONG-ACCURACY.md).

## Checking a change

[scripts/gate.sh](scripts/gate.sh) compares recorded tokens, the saved state for steps of 1, 8, 256 and 512 tokens, and guessing on and off. `EXTRA=all` adds more step sizes, a long text, three texts together, and the kernels against plain sums.

```sh
bash scripts/gate.sh $MODEL/model-00001-of-00001.safetensors
```

Last pass: commit `96948b9`, 11 of 11 checks with Base and 12 of 12 with Instruct and the RedHatAI drafter, 0 mismatches in 105,992 results.

## What is missing

- **Instruct accuracy on answers.** Measured on prompts only.
- **Accuracy past 1,600 tokens.** Speed is measured there, quality is not.
- **Top-p, top-k and min-p.** `ix` has a temperature and a seed.
- **A link from Lean to the real code.**

Much more speed would need a better drafter. In a calculation for 14 coding and reasoning prompts, without CPU time, perfect guesses give about 210 tokens/s. There this drafter gives at most about 142, even if the number of guesses were chosen in hindsight [E].

## Where things are

| | |
|---|---|
| [docs/HOW-IT-WORKS.md](docs/HOW-IT-WORKS.md) | The model and every shortcut, with drawings and maths |
| [docs/PROOFS.md](docs/PROOFS.md) | What is proved, tested and open |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Every step that made it faster, and the ideas that lost |
| [engine/](engine/README.md) | The engine: Swift, Metal kernels, tests |
| [cli/](cli/README.md) | The chat window: TypeScript, and a Python bridge to the engine |
| [lean/spec/](lean/spec/IxSpec) · [checker/](checker/README.md) | Proofs, and a symbolic check of compiled kernels |
| [ref/](ref/README.md) | Slow, readable CPU version of the model |
| [probes/](probes) | Hardware tests, benchmarks and all results |
| [spec/](spec) · [GOAL.md](GOAL.md) · [packets/](packets/BOARD.md) | Design documents, targets and task board. They describe more than is built |
| [viz/](viz/index.html) | Source of the interactive page |
| [refsrc/](refsrc) | Read-only SGLang reference code (Apache-2.0) |
