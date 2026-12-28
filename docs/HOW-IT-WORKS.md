# How the engine works

The long version. The short one is in the [README](../README.md). [M] measured, [S] from a source, [E] estimated.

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

The engine is about 1,700 lines of Swift and 2,500 lines of Metal. [engine/README.md](../engine/README.md) lists what each file holds.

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

Every equation, with rounding and sources: [spec/refmath.md](../spec/refmath.md).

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
So one order is fixed. The one exception is attention over prompts, which runs on the matrix units unless `IX_EXACT=1` is set. For dense layers, the 2,304 columns are cut into blocks of 16 and dealt out to 16 chains:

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
Details: [probes/chunk-mm/README.md](../probes/chunk-mm/README.md).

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
- **Neural drafter** (off by default): the published ones were trained for the Instruct model. There the RedHatAI drafter writes the first 128 tokens of 14 prompts at 126 (reasoning) to 145 (Python code) tokens/s, against 68 to 70 without it in an earlier series [M]. Over 24 kinds of text and up to 256 tokens it averages 115 to 119, from 92 to 162 per kind ([table](../probes/categories/RESULTS.md)) [M]. In one shared series it beat the incoai drafter by 7 to 8% [M]. On texts of 2,000 to 10,000 tokens the two tie [M]. On Base the incoai drafter gains about 1.5% on fresh text [E].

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

Data: [round.json](../probes/instruct/round.json).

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
