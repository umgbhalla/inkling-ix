# Instruct with the published drafter

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) is the Instruct model. It has the same shape as Base, so the same engine runs it.
[DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) was trained to guess its next tokens. The engine checks every guess, so the text stays the same.
We trained nothing. `engine/setup_instruct.sh` only fits a small lookup table, on two of our texts and one answer the model writes during setup.

## First 128 tokens, 14 public prompts

Tokens per second while writing, one text at a time [M]. Each prompt ran once per way, taking turns.

| Prompts | Plain | Copy drafting | Copy + DFlash2 | With prompt reading |
|---|---:|---:|---:|---:|
| 4 Python functions to complete | 72.1 | 74.3 | **138.8** | 61.3 → 102.2 |
| 10 coding questions, chat | 73.5 | 78.0 | **121.4** | 64.6 → 98.5 |

DFlash2 was faster on 14 of 14, and all 1,792 tokens were the same in all three ways. Per prompt: [results.csv](results.csv).
On the chat questions these first 128 tokens are all "thinking". An earlier study by ix-astra, on the engine before attention in blocks, got 139 and 120.

## 300 tokens of our own question

hashmap, on a cool Mac, once in each of the three orders [M]: plain 73, 73, 73, copy + DFlash2 87, 87, 87. Very steady, but a gain of only 20%: the drafter guesses this text less well (159 of 228 guesses kept).

## Whole answers

Up to the end of the answer, at most 3,000 tokens, with 25 seconds of rest between runs [M]:

| Prompt | Order | Tokens | Plain | Copy + DFlash2 |
|---|---|---:|---:|---:|
| mt128 | DFlash2 first | 1,609 | 65 | **82** |
| hashmap | DFlash2 second, plain last | 3,000 | 46 | **71** |
| mt125 | DFlash2 last | 3,000 | **56** | 51 |
| mt125 | DFlash2 first | 3,000 | 61 | **86** |

Tokens were the same every time. The speeds are not a fair race: **a run on a warm Mac is much slower**, so the order decides a lot.
The gain is smaller than on the first 128 tokens. How much smaller needs longer rests and more prompts.

## One round in detail

[round.txt](round.txt) draws one round of he0: 7 guesses, 6 right, 37.6 ms [M]. [round.json](round.json) holds its tokens, times and the 8 experts of each token in all 48 layer runs.
It was recorded with a temporary build that is not in the repo.

## Run it

```sh
python3 probes/instruct/run.py engine/build-instruct MODEL.safetensors DFLASH2.safetensors 128 probes/instruct/inputs/*.ids   # COUNT 0: whole answers
```

Not tested: the quality of the answers, several questions in one chat, and the loss of Instruct against the CPU reference.

**Prompts:** he0 to he3 are the first four prompts of [HumanEval](https://github.com/openai/human-eval) (MIT). mt121 to mt130 are the first turns of the coding questions of
[MT-Bench](https://github.com/lm-sys/FastChat) (Apache-2.0), in the model's chat format. hashmap is ours. All are stored as token numbers.
