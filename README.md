# inkling-ix

An inference engine for one model on one computer:
[Inkling-2-Mini-Base](https://huggingface.co/thinkingmachines/Inkling-2-Mini-Base) on an Apple M4 Max with 64 GB. It also runs the Instruct version.
It runs the official weights, is written from scratch in Swift and Metal, and uses Lean 4 to prove, on models of the code, that its main shortcuts do not change the output.

**Status:** works end to end, greedy output only. Built for and tested on this one Mac.

## Results

| | First version | Now | llama.cpp, same Mac |
|---|---:|---:|---:|
| Writing, short text | 32 tokens/s | **73 tokens/s** | 42.6 |
| Writing, 65,536 tokens into a text | 22 | **45 tokens/s** (GPU time) | not measured |
| Writing 8 texts at once, in total | not possible | **235 tokens/s** (29 per text) | not measured |
| Writing with the **Instruct** model and a published drafter (RedHatAI), first 128 tokens of 14 prompts | not possible | **126 tokens/s** on reasoning, **145** on Python code | not measured |
| Writing text that repeats itself | 32 | **81 to 166 tokens/s** in the main test | not measured |
| Reading a 1,208-token prompt | 49 | **636 tokens/s** | 360 |
| Loss against our slow CPU reference | | **−0.0030 ± 0.0064 nats**: no visible loss | not measured |

All measured here [M]. Elsewhere, [S] means from a source and [E] estimated.
"First version" is the first one that could do the job, so 22 at 65,536 tokens is from today, not from the first day.
llama.cpp ran an NVFP4 file with an 8-bit attention and output head, so it did not use exactly the same weights.
All rows are for Base unless they say Instruct. The Instruct gain depends on the text: our own question gained only 20% over 300 tokens, 73 → 87. Over whole answers it also depends on how warm the Mac is: from 56 → 51 to 46 → 71 tokens/s ([details](probes/instruct/README.md)).
The speed at 65,536 tokens was timed with empty caches: it says nothing about quality there. Accuracy has been checked on 1,600 tokens.

**What made the difference**

1. **One order of additions.** Single tokens, prompt chunks, guesses and several texts all add up in the same order, so every mode gives the same bits and any fast path can be checked against the slow one.
2. **A certified 5-bit output head.** It reads a small table first and proves which of the 200,058 words can still win.
3. **Experts for many readers.** One kernel for 32 rows on prompts, another for one to four readers.
4. **Dense weights in 12 bits, without loss.** 1.29 GB becomes 1.03 GB, and every value is checked.
5. **Attention in blocks** for long texts: all GPU cores work, and keys are read once instead of three times.
6. **A drafter trained for the right model.** The published DFlash2 drafters are made for Instruct. There the one by RedHatAI about doubles the speed on Python code and adds about 80% on reasoning over the first 128 tokens. On Base, the one by incoai only breaks even. Every token stays the same.

### What Lean did here

97 theorems and lemmas, no `sorry`. They were used in four ways:

| Use | What it gave us |
|---|---|
| **Allow a shortcut** | An output word skipped by the table cannot win, given its error bounds. Guessing ahead prints the plain text however bad the guesses, if a step over many tokens equals single steps. Texts written together cannot change each other, if each has its own state. 12-bit packing gives back every value. Matrix products are the same for many tokens as for one, given two measured facts: how the matrix instruction adds, and that the compiler keeps the order |
| **Allow a change of order** | Attention in blocks of 4,096 changes nothing up to 4,096 tokens, for any rounding, and counts every position exactly once beyond |
| **Show the limit** | One token at a time cannot pass 105 tokens/s on this Mac if it reads all its weights from memory, with dense weights in 16 bits. With 12 bits the same sum gives about 117 [E]. That is why we work on several tokens per step |
| **Find bugs** | Writing down the assumptions of the drafting proof exposed a bug in the program that no test had hit |

**What Lean does not do here:** it does not verify the Swift and Metal code itself. The proofs are about models of the code, written by hand. The link is made by tests:
a [checker](checker/README.md) compares compiled kernels formula by formula, and a [gate](scripts/gate.sh) compares whole runs byte by byte. Details: [What is proved](#what-is-proved).

**Contents:** [Results](#results) · [Quick start](#quick-start) · [How it fits together](#how-it-fits-together) · [The model](#the-model) · [The shortcuts](#the-shortcuts) · [What is proved](#what-is-proved) · [Accuracy](#accuracy) · [Research checkpoints](#research-checkpoints) · [Checking a change](#checking-a-change) · [Repository map](#repository-map) · [What is missing](#what-is-missing)

## Quick start

You need an Apple silicon Mac with Xcode's Metal compiler, and the model folder from Hugging Face (19.5 GB).
It has only been built and tested on one M4 Max with macOS 26.

```sh
MODEL=/path/to/Inkling-2-Mini-Base

bash engine/build.sh                                   # builds engine/build/ix and ix.metallib
uv run --with numpy python engine/build_head.py $MODEL/model-00001-of-00001.safetensors   # once: table for the fast output head
python3 engine/build_packed.py $MODEL/model-00001-of-00001.safetensors   # once, optional: 12-bit attention weights, 1 GB
uv run --with tokenizers==0.23.1 python engine/ix.py $MODEL "The lighthouse keeper" 64
```

Without the files from the second and third step, the engine reads the original weights: same tokens, slower.

To write several texts at once, put the path of one token id file per line in LIST:
`engine/build/ix together MODEL.safetensors LIST COUNT`. Up to 8 share every step, and each comes out as if it ran alone.
This is the Base model. It continues text and does not follow instructions.

**To ask questions, use the Instruct model** with [the drafter by RedHatAI](https://huggingface.co/RedHatAI/Inkling-2-Mini-speculator.dflash2). [The one by incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) also works and is about 7% slower. The setup takes about 3 minutes, trains nothing, and keeps its files apart in `engine/build-instruct`:

```sh
CHAT=/path/to/Inkling-2-Mini; DRAFTER=/path/to/RedHatAI-DFlash2/model.safetensors

bash engine/setup_instruct.sh $CHAT $DRAFTER
IX_DRAFTER=$DRAFTER uv run --with tokenizers==0.23.1 python engine/ix.py --chat $CHAT "How does a hash map handle collisions?"
```

It thinks first, then answers. `--effort 0` asks for the least thinking.

| Setting | Effect |
|---|---|
| `IX_CHUNK=n` | Most prompt tokens per step, up to 256. Must not change a single bit |
| `IX_LANES=n` | Most texts per step in `together`, 1 to 8. Must not change a single token |
| `IX_DRAFT=0` | Turns off copy drafting |
| `IX_DRAFTER=file` | Turns on the neural drafter. Worth it on Instruct, about break-even on Base. Takes the RedHatAI or the incoai file. Needs a table fitted to that file: `engine/setup_instruct.sh`, or `engine/build_drafter.py` for Base |
| `IX_STOP=id` | Ends the text right after this token. Instruct ends an answer with 200006 |

Other commands (profile, trace, state and more) are listed at the top of [engine/main.swift](engine/main.swift).

## How it fits together

The GPU does the arithmetic. The CPU prepares commands, compares guesses and decides what to run next.
Both use the same memory, so the weight file is mapped once and never copied.

```mermaid
flowchart LR
  T["Text"] --> TK["Tokenizer<br/>ix.py"]
  TK --> P["Read the prompt<br/>up to 256 tokens per step"]
  P --> D["Write<br/>1 token, or up to 29 with guesses"]
  D --> O["Tokens to text"]
  D -->|"next token"| D
  SSD[("SSD<br/>19.5 GB weights")] -->|"mapped, not copied"| W[("Unified memory<br/>weights")]
  W -->|"about 4.5 GB read per token"| G["GPU<br/>48 layer visits"]
  K[("Attention memory<br/>40 rings, 8 growing")] <--> G
  P --> G
  D --> G
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class G gpu
  class SSD,W,K mem
```

The engine is about 1,700 lines of Swift and 2,500 lines of Metal. [engine/README.md](engine/README.md) lists what each file holds.

## The model

There are 24 layers, but layers 6 to 17 run three times. That makes **48 layer visits per token**.
Each loop pass starts again from the output of layer 5 and gets messages from the pass before it.

```mermaid
flowchart LR
  E["Embedding<br/>2,304 values"] --> A["Layers 0-5"]
  A --> P1["Pass 1<br/>layers 6-17"]
  A --> P2["Pass 2<br/>layers 6-17"]
  A --> P3["Pass 3<br/>layers 6-17"]
  P1 -.->|"messages"| P2
  P2 -.->|"messages"| P3
  P3 --> C["Layers 18-23"]
  C --> H["Output head<br/>200,058 tokens"]
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class P1,P2,P3 gpu
```

Inside one visit:

```mermaid
flowchart TB
  S["Results of earlier blocks"] --> M1["Mix blocks<br/>softmax over depth"]
  M1 --> N1["Loop controller, norm"]
  N1 --> Q["Queries, keys, values"]
  Q --> CV["Short conv<br/>this token and 3 before"]
  CV --> AT["Attention<br/>24 heads, 8 key/value heads"]
  KV[("Keys and values")] <--> AT
  AT --> A2["Gates, short conv"]
  A2 --> M2["Mix blocks, controller, norm"]
  M2 --> RT["Router<br/>picks 8 of 128"]
  RT --> X["8 experts<br/>4-bit in layers 0-19, 8-bit in 20-23"]
  M2 --> X
  X --> C2["Sum, short conv"]
  C2 --> OUT["Add to the running result"]
  A2 --> OUT
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class AT,X gpu
  class KV mem
```

- Loop controllers run only in passes 2 and 3.
- Layers 5, 11, 17 and 23 see the whole text. The others see the last 1,024 tokens.
- There are no rotary positions. Position enters through a learned distance bias, the short convs and, on long texts, a length factor.

The main equations, without the intermediate rounding steps:

$$s_{hj}=\frac{\hat q_h\cdot\hat k_j}{\sqrt{128}}+\mathrm{bias}_h(i-j)\qquad
a_h=\sigma(g_h)\odot\sigma(\ell_h-z_h)\sum_j \mathrm{softmax}_j(s_h)\,\hat v_j\qquad
\ell_h=\ln\sum_j e^{s_{hj}}$$

$$\gamma_k=8\,\frac{\sigma(\zeta_k)}{\sum_{k'}\sigma(\zeta_{k'})}\qquad
y=\sum_{k=1}^{8}W^{(2)}_k\Big[4\tanh\tfrac{g}{4}\;\sigma(g)\;25\tanh\tfrac{u}{25}\;\gamma_k\Big]\qquad (g,u)=W^{(13)}_k x$$

Every equation, with rounding and sources: [spec/refmath.md](spec/refmath.md).

## The shortcuts

Memory sets the limit for one token at a time. At 500 GB/s and about 4.5 GB per token, that is about 111 tokens/s [E].
The engine reaches 73 [M]. Going further means reading fewer bytes, or letting several tokens share one read.

### 1. Skip output rows that cannot win

```mermaid
flowchart LR
  H["Last hidden state h"] --> S["Score 200,058 rows<br/>with a 5-bit copy"]
  S --> B["Give each score<br/>an error radius r"]
  B --> F{"Best case below<br/>another row's<br/>worst case?"}
  F -->|"yes"| X["Drop the row"]
  F -->|"no, 5 rows in the median"| R["Read the row in full"]
  R --> T["Best token"]
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class T proved
```

$$|\mathrm{rough}_i-\mathrm{full}_i|\le r_i=\lVert h\rVert\,\lVert w_i-q_i\rVert+\varepsilon^{\mathrm{rough}}_i+\varepsilon^{\mathrm{full}}_i
\qquad\text{drop } i \text{ if}\quad \mathrm{rough}_i+r_i<\max_j(\mathrm{rough}_j-r_j)$$

This reads 0.30 GB, not 0.93 GB. If too many rows survive, the engine reads the full head.

### 2. One order for every sum

Rounded addition depends on order. If prompt chunks and single tokens added in different orders, they would give different bits.
So one order is fixed. For dense layers, the 2,304 columns are cut into blocks of 16 and dealt out to 16 chains:

```text
              block of 16 columns
chain  0   [   0-15 ] -> [ 256-271 ] -> [ 512-527 ] -> ...  9 blocks  -> c0  --+
chain  1   [  16-31 ] -> [ 272-287 ] -> [ 528-543 ] -> ...            -> c1  --+
chain  2   [  32-47 ] -> [ 288-303 ] -> [ 544-559 ] -> ...            -> c2  --+--> ((c0 + c1) + c2) + ... + c15
  ...                                                                          |
chain 15   [ 240-255] -> [ 496-511 ] -> [ 752-767 ] -> ...            -> c15 --+

one token at a time:  groups of 4 columns  \  same chains,
prompt chunks:        groups of 8 columns  /  same bits
```

This works because Apple's matrix instruction adds as a plain left-to-right chain. Apple does not document that. We measured it: 1,696 of 1,696 samples matched [M].
Details: [probes/chunk-mm/README.md](probes/chunk-mm/README.md).

### 3. Guess ahead, then check

A step for 8 texts takes about 34 ms, against 14 ms for one token, from the speeds above [E]. A step that checks 7 guesses costs about the same: 34 to 35 ms in one recorded run [M]. So it pays when a step yields about 3 tokens or more.

```mermaid
sequenceDiagram
  participant D as Drafter
  participant C as CPU
  participant G as GPU
  Note over D: copies earlier text,<br/>or the neural drafter
  D->>C: sat · on · the · red
  C->>G: run all guesses in one step
  G->>C: engine's own picks: sat · on · the · old
  Note over C: keep up to the first miss,<br/>plus the engine's pick there
  C->>C: text grows by "sat on the old"
  Note over C,G: the row written for "red"<br/>is overwritten later
```

A guess is kept only if the engine would have picked the same token. A bad guess costs time and never changes the text.

- **Copying** (on by default): used when the last 8 tokens appeared before. 2.0 to 2.8 times faster on repeating text, no change on fresh text [M].
- **Neural drafter** (off by default): the published ones were trained for the Instruct model. There the RedHatAI drafter writes the first 128 tokens of 14 prompts at 126 (reasoning) to 145 (Python code) tokens/s, against 68 to 70 without it in an earlier series [M]. In one shared series it beat the incoai drafter by 7 to 8% [M]. On texts of 2,000 to 10,000 tokens the two tie [M]. On Base the incoai drafter gains about 1.5% on fresh text [E].

#### One real round, as the GPU ran it

The Instruct model is completing Python code and has 250 tokens behind it. The drafter guessed 7 tokens, and 6 were right.

```text
1  THE ROUND ON THE CLOCK   one mark = 1/3 ms

GPU   ▒▒▒▒▒▒▒▒▒▒ █████████████████████████████████████████████████████████████████████████████████████████████████████ next round
      │          ╰ big model: ONE job for all 8 tokens, 33.7 ms
      ╰ drafter, 3.3 ms
CPU   about 0.6 ms in total: picks how many guesses to check, compares the answers


2  GPU FROZEN IN THE MIDDLE OF THAT JOB   layer run 23 of 48 (layer 10, second pass)

slot  token in    kv rows this token may read    layer runs: █ done  ◆ now  · not yet                  its pick, after run 48
250   '           0-249 + ■·······               ██████████████████████◆·························      )         ✓ = guess in slot 251
251   )           0-249 + ■■······               ██████████████████████◆·························      newline   ✓ = guess in slot 252
252   newline     0-249 + ■■■·····               ██████████████████████◆·························      3 spaces  ✓ = guess in slot 253
253   3 spaces    0-249 + ■■■■····               ██████████████████████◆·························       [        ✓ = guess in slot 254
254    [          0-249 + ■■■■■···               ██████████████████████◆·························      '         ✓ = guess in slot 255
255   '           0-249 + ■■■■■■··               ██████████████████████◆·························      (         ✓ = guess in slot 256
256   (           0-249 + ■■■■■■■·               ██████████████████████◆·························      ()        ✗ guess was '
257   '           0-249 + ■■■■■■■■               ██████████████████████◆·························      ,         thrown away
                                                                       ▲
                                                                       ╰ all 8 tokens are in the same layer at the same moment


3  INSIDE THAT ONE LAYER   main steps, in order. Each step handles all 8 tokens before the next one starts

mix ──▶ q k v ──▶ write 8 kv rows ──▶ attention ──▶ router ──▶ group tokens by expert ──▶ experts ──▶ add to each token
        │                                                                                 │
        ╰ each weight loaded once, used for 8        each expert loaded once per layer ───╯


4  THE REAL EXPERT PICKS IN THAT LAYER   128 experts, one column each

250  ··█······█···········█··█············█····█··························█······█···················································
251  ··█···██·█···········█··█·····································█································································█
252  ······██·█···································█················█···█·············································█·············█·
253  ··█···██·█········█··█·······················█················█·································································
254  ··█····█·█·······██··█·······················█·············█····································································
255  ··█··█···············█····················█···█·····················█·························█·········█·······················
256  ··█············█········█··█··············█··█······················█······················································█····
257  ··█············█·····█··█··············█··█·························█·························█·································
load   ▲  ▲▲▲ ▲     ▲ ▲▲  ▲  ▲  ▲         ▲ ▲  ▲  ▲▲            ▲  ▲   ▲ ▲▲      ▲                 ▲         ▲       ▲          ▲  ▲▲
     28 experts loaded for 64 picks. Average over all 48 layer runs in this job: 27.6


5  WEIGHTS READ BY THE BIG MODEL   one mark = 0.3 GB, calculated from the picks and the code

this job      ▒▒▒▒▒▒▒▒▒█████████████████████░░░ 10.0 GB for 7 new tokens   ▒ dense 2.7   █ experts 6.4   ░ output head 0.9
plain, 7 runs ▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒▒███████████████████████████████████████████░░░░░░░ about 32 GB


6  KV CACHE AFTER THE CHECK

slot    0 ··· 249 250       251       252       253       254       255       256       257
row     final     final     final     final     final     final     final     final     stale
                                                                                        ▲
                                                                                        ╰ next round starts here with "()", overwrites it
```

**7 new tokens in 37.6 ms** [M]. Plain writing took 14.0 ms per token in the same test, so about 98 ms for 7 [E].
This was a good round. Over all 128 tokens of that text it was 93 against 72 tokens/s, with the same tokens [M].

- **Recorded:** tokens, picks, experts and times. The experts come from running the same step a second time, which gave the same picks.
- **Taken from the code:** the order inside the job. Which GPU core does what at each moment was not recorded.
- **Not the whole story:** memory alone explains about 20 of the 34 ms, at 510 GB/s [E]. The drafter's own reads are not in picture 5.
- **Smaller copies are for single tokens.** A step over several tokens reads the dense weights in 16 bits, and from 4 checked tokens on also the full output head.

Data: [round.json](probes/instruct/round.json).

### 4. Memory that wraps around

Most caches are rings. A rejected guess leaves a stale row behind, which is safe as long as no step lands on a row that is still needed:

$$\text{look back }W,\ \text{step of }K,\ \text{ring of }N:\qquad W+K\le N$$

| Ring | W | K | N |
|---|---:|---:|---:|
| Short conv inputs | 3 | 29 | 32 |
| Local keys and values | 1,023 | 256 | 1,280 |

```text
slot   0  1  2  3  4 | 5  6  7 | 8  9 10 11 ... 29 30 31
       w  w  w  w  w | N  N  N | w  w  w  w  ...  w  w  w      N = still needed, w = written by one step of 29 tokens
                                 ^ the step starts here and wraps around; a 30th token would hit slot 5
```

### 5. Tokens share experts

Eight neighbouring tokens use 28.8 different experts per layer [M]. Random picks would need 51.6.
In a prompt chunk, tokens that chose the same expert are grouped so its weights are read once for the group.

## What is proved

Green is proved in Lean. Amber is tested bit for bit. Red is not established yet.

```mermaid
flowchart TB
  GOAL["The fast engine prints the same tokens<br/>as running one token at a time"]
  DL["Guessing ahead changes nothing<br/>DraftLoop.engine_eq_plain"] --> GOAL
  HD["The winner always survives the head screen<br/>SumError.certified_head"] --> GOAL
  RG["Rings never lose a needed row<br/>conv_ring_roomy, local_ring_roomy"] --> DL
  CH["A step over many tokens<br/>equals single steps"] --> DL
  MM["Matrix products<br/>SumOrder.one_token_eq_chunk"] --> CH
  AN["Attention, norms, controllers"] --> CH
  FA["Measured facts: how the matrix instruction adds,<br/>compiler keeps the order"] --> MM
  EC["Error constants in the head kernel<br/>argued in comments"] --> HD
  GAP["Lean models match<br/>the Swift and Metal code"] --> GOAL
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class DL,HD,RG,MM proved
  class CH,AN,FA tested
  class GAP,EC,GOAL open
```

| Claim | Status | Where |
|---|---|---|
| 4-bit rounding picks the nearest value, in 32-bit floats | proved | [QuantE2M1](lean/spec/IxSpec/QuantE2M1.lean) |
| Matrix products: many tokens equal one at a time, for any rounding | proved, from the measured facts | [SumOrder](lean/spec/IxSpec/SumOrder.lean) |
| One token at a time stays below 105 tokens per second, with any mix of GPU, CPU and NPU | proved for dense weights in 16 bits, if a step reads all its weights from memory at the measured speed. Not redone for 12 bits | [Engine](lean/spec/IxSpec/Engine.lean) |
| A 4-bit expert sum, before its two final factors, is an exact 64-bit integer, in any order of its blocks | proved, not used by a kernel yet | [ExactExpert](lean/spec/IxSpec/ExactExpert.lean) |
| Guessing ahead prints the plain text, for any drafter | proved, if many tokens equal one at a time, each token reads only its window, the GPU repeats itself, and a step's token numbers do not change before it ran | [DraftLoop](lean/spec/IxSpec/DraftLoop.lean) |
| Several texts at once: each ends as if it ran alone, whatever the schedule | proved, if each text has its own state | [Together](lean/spec/IxSpec/Together.lean) |
| Time of a drafting round, and the most that each idea can save | arithmetic proved. The time model is a fit to measured checks and is tested on three other runs, not proved | [Round](lean/spec/IxSpec/Round.lean) |
| Global attention in blocks: no change up to 4,096 positions, every position counted once beyond | proved | [Blocks](lean/spec/IxSpec/Blocks.lean) |
| 12-bit packing gives back every value of a row whose exponents span at most 16 values. Other rows stay unpacked | proved | [RowWindow](lean/spec/IxSpec/RowWindow.lean) |
| Skipped output rows cannot win, rounding included | method proved | [NoLoss](lean/spec/IxSpec/NoLoss.lean), [SumError](lean/spec/IxSpec/SumError.lean) |
| Compiled chunk kernels of a layer visit: many tokens equal one at a time | checked symbolically at key sizes and positions. Not covered: the tile planner, attention in blocks. The checks of chunk attention are from before it worked in blocks | [checker](checker/README.md) |
| The whole engine: many tokens equal one at a time | tested | [Checking a change](#checking-a-change) |
| The engine computes the published model | tested on one text | [Accuracy](#accuracy) |

**The main gap:** the Lean models were written by hand after the code. No tool checks yet that the two match.

The proofs use no `sorry`. Those about 12-bit packing ([RowWindow](lean/spec/IxSpec/RowWindow.lean)) use `bv_decide`, which also trusts Lean's compiler. The others need only Lean's standard axioms. To check them:

```sh
cd lean/spec
lake exe cache get        # prebuilt Mathlib; do not build it from source
lake build
lake env lean scripts/axioms.lean
```

## Accuracy

The same 1,600 tokens, scored by the engine and by the slow CPU reference in [ref/](ref/README.md) [M]:

| Compared with the engine | Loss difference | KL divergence | Same top token |
|---|---:|---:|---:|
| CPU reference | −0.0030 ± 0.0064 | 0.0193 | 94.2% |
| Control: our own engine, other order of additions | −0.0039 ± 0.0066 | 0.0192 | 94.1% |

The engine is as far from the reference as it is from itself with another valid order of additions. The model rounds its own signals to 4 bits,
so a change in the last bit can flip a rounded value.

This was one text, and a steady loss below about 0.013 nats would not show. Our reference has not been compared with another implementation yet.
Full result: [LONG-ACCURACY.md](probes/results/LONG-ACCURACY.md).

## Research checkpoints

Each checkpoint is one finding, what was built from it, and what it changed. Later ones build on earlier ones.

```mermaid
flowchart LR
  M["Measure"] --> F["Finding"]
  F --> A["Argue or prove<br/>the output stays the same"]
  A --> B["Build it"]
  B --> C{"Same output,<br/>and faster?"}
  C -->|"yes"| K["Checkpoint"]
  C -->|"no"| D["Drop it,<br/>keep the result"]
  K --> M
  D --> M
  classDef proved fill:#1f6f54,stroke:#0f3d2e,color:#ffffff
  classDef tested fill:#9a6700,stroke:#5c3d00,color:#ffffff
  classDef open fill:#8b2c2c,stroke:#561a1a,color:#ffffff
  classDef gpu fill:#1f4f82,stroke:#0e2b4a,color:#ffffff
  classDef mem fill:#17635f,stroke:#0b3a37,color:#ffffff
  class K proved
  class D open
```

| # | Found | Built | Changed |
|---:|---|---|---|
| 1 | Memory reads top out at 510 GB/s, and one token needs 5.66 GB. [Evidence](probes/results/CLEAN.md) | Weights mapped straight into the GPU. Work ranked by bytes read | A known limit: 88 tokens/s [E] with plain reads |
| 2 | Fast code needs something slow and readable to be compared with | CPU reference with every rounding step of the model. [ref/](ref/README.md) | Every kernel has values to match |
| 3 | Small steps ran on a few GPU threads while the rest sat idle | Controllers, block mixing and router spread over many threads | 32.4 → 53.3 tokens/s |
| 4 | A 5-bit copy of the output head leaves 5 of 200,058 rows in the median. [Evidence](probes/results/REAL-ACTIVATIONS.md) | Certified output head, with a proof that the winner stays in | 53.3 → 56.7 tokens/s, limit up to 99 [E] |
| 5 | 4-bit rounding only needs comparisons with midpoints, and those are exact in 32-bit floats | Rounding and weight unpacking done in registers, without tables | 56.7 → 65.8 tokens/s, with fused norms |
| 6 | Apple's matrix instruction adds as one left-to-right chain. [Evidence](probes/chunk-mm/README.md) | One order of additions for single tokens and prompt chunks | Prompts 280 → 365 tokens/s, same bits at every chunk size tested |
| 7 | Most expert groups in a chunk are small and left wide tiles half empty | Tiles for 2, 4, 8 and 16 tokens | Prompts 365 → 401 tokens/s. An 8-token step fell from 106 to 59 ms |
| 8 | Neighbouring tokens share experts: 28.8 different ones for 8 tokens, not 51.6 | Several guesses checked in one step. Copy drafting | 2.0 to 2.8 times faster on repeating text |
| 9 | The published drafter's confidence can be trusted, but its guesses are weak on Base. [Evidence](probes/speculation/README.md) | Guess count chosen by confidence. Drafter call cut from 8.3 to 3.2 ms | About break-even, so off by default. Not pursued further |
| 10 | Changing only the order of additions moves predictions as far as the reference does. [Evidence](probes/results/LONG-ACCURACY.md) | A control run next to every long accuracy test | The gap to the reference is explained, no visible loss |
| 11 | Writing down the assumptions of a proof exposes host bugs | Drafting loop proved. Each step now owns its token numbers | One bug fixed that no test had hit |
| 12 | Kernels re-read the same values, and prompt chunks sent one GPU command per token | Values kept in registers, loops unrolled, one command per chunk | Writing 66.5 → 69, prompts 401 → 430 tokens/s, then about 7% less prompt time in a paired test |
| 13 | Experts with many readers in a prompt chunk were served 8 rows at a time | 32 rows per group, with each result of a tile proved to have exactly one writer | 1,208-token prompt 2.49 → 1.90 s, 485 → 636 tokens/s, same tokens |
| 14 | 81% of the dense attention rows fit in 12 bits per value without loss | Packed copy, every value checked when it is built | Writing 68 → 73 tokens/s, same tokens |
| 15 | A step for 8 tokens costs about 3 single steps, and nothing ties those tokens to one text | One set of caches per text. [Proof](lean/spec/IxSpec/Together.lean) that the schedule cannot change a text | 8 texts at once: 212 tokens/s in total |
| 16 | Experts with one to four readers fetched their inputs again for every row | Two rows per thread share one read | 8 texts at once 212 → 235 tokens/s, same tokens |
| 17 | Past 1,024 tokens, attention read memory at a seventh of its speed: 24 groups for 40 cores, each key read three times. [Evidence](probes/context/README.md) | Blocks of 4,096 positions, three query heads per group | At 65,536 tokens 46 → 22 ms per token |
| 18 | In checks of up to 8 tokens, experts with 5 to 8 readers took 8.4 ms for 1.6 ms of reads | Two narrow jobs instead of one wide one, and the RedHatAI drafter | Python code 133 → 145, reasoning 112 → 126 tokens/s, same tokens |

All results are [M] unless marked. The first controller change altered some orders of addition, so its tokens differ from the first version.

### Where the speed came from

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#3b7dd8, #e08a2e"}}}}%%
xychart-beta
  title "Writing, tokens per second (llama.cpp: 42.6)"
  x-axis ["first run", "controllers", "router", "5-bit head", "rounding", "experts", "one order", "loops", "12 bits"]
  y-axis "tokens/s" 0 --> 80
  bar [32.4, 41.8, 53.3, 56.7, 62, 65.8, 66.5, 69, 73]
  line [42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6, 42.6]
```

```mermaid
%%{init: {"themeVariables": {"xyChart": {"plotColorPalette": "#3b7dd8, #e08a2e"}}}}%%
xychart-beta
  title "Reading a 1,208-token prompt, tokens per second (llama.cpp: 360)"
  x-axis ["one by one", "32 at a time", "128", "256, matrix unit", "thin tiles", "parallel chains", "32-row experts"]
  y-axis "tokens/s" 0 --> 680
  bar [49, 195, 280, 365, 401, 430, 636]
  line [360, 360, 360, 360, 360, 360, 360]
```

The orange line is llama.cpp. The GPU clock on this Mac sometimes dips by up to half, so these are runs at normal clock.

### Dropped, with the reason

| Idea | Finding |
|---|---|
| Losslessly compressed expert weights | 3.97 bits of information in 4 bits: nothing to gain |
| Attention on the matrix unit | 4 times faster alone, but its one-token form is slower and would cost writing speed |
| Skipping expert columns with zero input | Proved exact, but saves at most 12.7% of the bytes |
| Drafting with one loop pass of the model itself | A guess would cost 0.58 of a full step [E] |

### Next checkpoints

1. Cover the tile planner and the output head with the checker.
2. Prove that attention, norms and controllers give the same bits for many tokens as for one.
3. Compute the 4-bit experts as exact integers, so the order of additions stops mattering.

Every result, good or bad, is one line in [climb.jsonl](probes/results/climb.jsonl). Rejected GPU micro-changes are in [ENGINE-MICRO-REJECTS.md](probes/results/ENGINE-MICRO-REJECTS.md).

## Checking a change

```mermaid
flowchart TB
  C["Change a kernel"] --> B["Build"]
  B --> S{"Same saved state<br/>for chunk sizes<br/>1 to 256?"}
  S -->|"yes"| T{"Same tokens, with<br/>and without guesses?"}
  T -->|"yes"| V{"0 mismatches against<br/>plain scalar sums?"}
  V -->|"yes"| M["Time it against the old build,<br/>taking turns"]
  M --> P["Merge"]
  S -->|"no"| X["Reject"]
  T -->|"no"| X
  V -->|"no"| X
```

```sh
IX=engine/build/ix; W=$MODEL/model-00001-of-00001.safetensors
IX_CHUNK=1   $IX state $W prompt.ids a.bin
IX_CHUNK=256 $IX state $W prompt.ids b.bin
cmp a.bin b.bin && echo same
```

Here `prompt.ids` is a text file of token numbers. Use one longer than 1,280 tokens as well, so the ring wraps.
GPU tests go through [probes/harness/ixprobe](probes/harness/ixprobe), which waits for a quiet machine and flags disturbed runs.

**Full check:** [scripts/gate.sh](scripts/gate.sh) compares recorded tokens, the saved state for steps of 1 to 256 tokens, 4,865 tokens in two step sizes, drafting on and off, three texts together, and the kernels against plain sums. Last pass: commit `ce6ec7e`, 11 of 11 checks with Base and 12 of 12 with Instruct and the RedHatAI drafter, 0 mismatches in 105,992 results. The incoai drafter passed 12 of 12 one kernel fix earlier.

## Repository map

| Folder | Holds |
|---|---|
| [engine/](engine/README.md) | The engine: Swift host, Metal kernels, tests |
| [lean/spec/](lean/spec/IxSpec) | The proofs |
| [checker/](checker/README.md) | Compares compiled kernels symbolically |
| [ref/](ref/README.md) | Slow, readable CPU version of the model |
| [spec/](spec) | Design documents |
| [probes/](probes) | Hardware tests, benchmarks and all results |
| [packets/](packets/BOARD.md) | Task board, one card per change |
| [viz/](viz/index.html) | Source of the interactive page with the 3D model and the maths |
| [docs/research/](docs/README.md) | Research notes |
| [refsrc/](refsrc) | Read-only copy of the SGLang reference code (Apache-2.0) |

<details><summary>All design documents</summary>

The specs were written before the engine and describe more than is built, including a Rust workspace that does not exist yet.

| File | What |
|---|---|
| [00-principles](spec/00-principles.md) | Exactness ladder, readability rules |
| [01-model](spec/01-model.md), [refmath](spec/refmath.md) | The model as maths |
| [02-modules](spec/02-modules.md), [03-features](spec/03-features.md) | Planned modules and features |
| [04-verification](spec/04-verification.md), [16-formal-system](spec/16-formal-system.md) | Proof strategy and the end-to-end theorem |
| [05-hwmodel-search](spec/05-hwmodel-search.md), [15-perf-search](spec/15-perf-search.md) | Hardware model and speed search |
| [06-interp](spec/06-interp.md) | Looking inside the model |
| [07-bench](spec/07-bench.md) | Benchmarks |
| [08-apple-private](spec/08-apple-private.md) | Private Apple interfaces |
| [09-agent-prompts](spec/09-agent-prompts.md), [11-parallel-build](spec/11-parallel-build.md), [12-swarm](spec/12-swarm.md) | How several agents build this together |
| [10-behaviour](spec/10-behaviour.md) | Planned command line behaviour |
| [13-research-gaps](spec/13-research-gaps.md) | What is not known yet |
| [14-attention](spec/14-attention.md) | Attention shortcuts |
| [17-strategy](spec/17-strategy.md), [18-moonshots](spec/18-moonshots.md) | Strategy, ideas and their results |
| [GOAL](GOAL.md) | Targets, order of work, stop tests, budget |
| [20-design](spec/20-design.md) | The system design: network and Mac in Lean, everything else generated |
| [21-prompt-attention](spec/21-prompt-attention.md) | FlashAttention taken apart for this Mac, what Lean proves, and the shared-read kernel |
| [19-compounding](spec/19-compounding.md) | The next big changes, and the proof rule each must pass |

</details>

## What is missing

- **Accuracy past 1,600 tokens.** Speed is measured up to 65,536, quality is not. An 8,000-token prompt was read at 320 to 380 tokens/s on a warm Mac; longer prompts are not timed.
- **Instruct checks.** Its tokens are the same with and without drafting, but its loss against the CPU reference and the quality of its answers were not measured. One question at a time, no conversations.
- **Speed when warm.** Long runs heat the Mac and slow down, plain writing from 73 to as low as 46 tokens/s.
- **Sampling.** The engine always picks the top token.
- **Proofs for attention, norms and controllers.** Tested only.
- **A link from Lean to the real code.** Either generate the kernels from the spec or check them against it automatically.
- **More accuracy texts**, and a comparison of the CPU reference with another implementation.
- **The tile language and the tools for looking inside the model.** Specified, not built.
