# engine: Inkling-2-Mini-Base on the M4 Max GPU

Tokens in, tokens out. Official weights, mapped straight into the GPU, all 48 layer visits in one command buffer per token.

| File | Holds |
|---|---|
| Weights.swift | the mapped safetensors file and tensor offsets |
| Engine.swift | the visit schedule: which kernel runs on what, in what order |
| Draft.swift | copy drafting, and how many guesses are worth checking |
| Drafter.swift | the neural drafter, for both published DFlash2 files |
| Profile.swift | GPU time per stage |
| main.swift | the commands |
| kernels/stream.metal | embedding, norms, attention residual, controllers, short convs, residual update |
| kernels/attention.metal | cache write, query, relative bias, the 24 heads |
| kernels/moe.metal | router, activation quantisation, NVFP4 and MXFP8 experts |
| kernels/dense.metal | bf16 matrix products, greedy pick |
| kernels/head_screen.metal | the certified 5-bit output head |
| kernels/drafter.metal | kernels of the neural drafter |
| kernels/sample_final.metal, drafter_final.metal, gumbel.h | the output head and the drafter's pick with a temperature and noise |
| kernels/attention_far.metal | global attention of one token past 4,096 positions, in blocks |
| kernels/attention_team.metal | attention of 2 to 8 tokens at once, with more threads per group |
| kernels/lanes.metal | lane-packed attention projections for steps of 4 to 8 tokens [S] |
| kernels/whole.metal | matrix products with the 12-bit dense weights |
| kernels/rowpair.metal, plan.metal | experts of large prompt chunks, 32 rows per group, and their tile plan |
| Table.swift, build_packed.py, pack.cpp | the 12-bit dense weights: loading them, and building them once (optional). Table.swift also holds the table of layer 0 |
| Writer.swift | the decode loop: reads new tokens, writes an answer, checks guesses. Used by generate and chat |
| Chat.swift, chat.py | a chat that stays open: the engine side, and the side you type in |
| Together.swift | several texts at once |
| kernels/common.h | number formats and the one written sum order |
| build_head.py, build_drafter.py | tables for the output head and the drafter, built once |
| ix.py | text in, text out |
| fold_adapter.py | builds LoRA adapters into a copy of the model, with a strength for each. Then run build_packed.py for the copy |
| check.py | engine against the CPU reference in ref/, visit by visit |
| loss.py | loss of the engine and the reference on the same text |

## Settings

| Setting | Effect |
|---|---|
| `IX_CHUNK=n` | Most prompt tokens per step, up to 512. Must not change a single bit |
| `IX_EXACT=1` | Reads prompts with the exact attention order instead of the matrix units: slower, and other last bits. Written tokens always use the exact order |
| `IX_LANES=n` | Most texts per step in `together`, 1 to 8. Must not change a single token |
| `IX_DRAFT=0` | Turns off copy drafting |
| `IX_DRAFTER=file` | Turns on the neural drafter. Worth it on Instruct, about break-even on Base. Takes the RedHatAI or the incoai file. Needs a table fitted to that file: `engine/setup_instruct.sh`, or `engine/build_drafter.py` for Base |
| `IX_REST=s` | For measurements: reads one step at a time, prints its GPU time, and rests s seconds after each second of GPU work |
| `IX_STOP=id` | Ends the text right after this token. Instruct ends an answer with 200006 |
| `--temp T --seed S` | After the arguments of `ix generate` and `ix chat`. Draws tokens at temperature T, 0.01 to 100, instead of taking the best one. The same text, temperature, seed and model give the same answer, with or without guessing. Without `--seed`, `ix` uses seed 0, while `ix.py` draws one and shows it. Without `--temp`, or at 0, nothing changes |

`ix.py --chat` thinks first, then answers. `--effort 0` asks for the least thinking. It takes 0 to 0.99, or none, minimal, low, medium, high, xhigh, max.
Without a question it opens a conversation: the engine stays loaded, about 25 GB of memory, and reads only each new message. Old thinking stays in the chat. There is room for 16,384 tokens, `--room` changes that. `--speed` shows the speed after each answer.
`/more` goes on with a cut answer, `/paste` takes several lines, `/reset` starts again.
`--temp 0.7` lets answers vary. 0, the default, always picks the likeliest token. `--seed` repeats an answer. Without it every new chat gets its own seed, which is shown.

Several texts at once: put the path of one token id file per line in LIST, then run
`engine/build/ix together MODEL.safetensors LIST COUNT`. Up to 8 share every step, and each comes out as if it ran alone.

The [drafter by incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) also works and is about 7% slower than the one by RedHatAI.
Without the tables from build_head.py and build_packed.py the engine reads the original weights: same tokens, slower.
Other commands (profile, trace, state and more) are listed at the top of [main.swift](main.swift).

### Optional table for short steps

Instruct setup builds separate tables for single tokens and steps of 4 to 8 tokens [S].
To add only the short-step table to an existing build, run this from the repository root.

```sh
taskpolicy -b nice -n 19 python3 engine/build_packed.py --lanes MODEL.safetensors engine/build-instruct/lanes
```

The extra table and row map use 1.03 GB [M] on Instruct. The builder decodes and checks each BF16 word.
`engine/build-instruct/ix first MODEL.safetensors - engine/build-instruct/first` writes the table of layer 0: what its attention projects from each token id, 3.4 GB.
It has to be written again when the order of additions in the dense kernels or their rounding changes. `scripts/gate.sh` compares the engine with and without it.
Keep the table files and model immutable after setup. If you change or copy the model, rebuild the tables.
A missing table or a receipt that no longer matches the model or table files leaves the previous kernels in use.

## Changing and checking

Swapping a kernel: keep its buffers, run check.py, then measure.

What is proved (Lean, lean/spec/IxSpec, models written by hand after the code) and what is only tested:

| Part | Status |
|---|---|
| 4-bit rounding (scaled_e2m1) | proved in f32: QuantE2M1 |
| matrix products, one token or many | proved equal for any rounding: SumOrder. Rests on two measured facts, named there |
| drafting with ring caches and rejected guesses | proved to print the plain tokens: DraftLoop. Assumptions listed there |
| ring sizes, room for the full tiles in the expert tile table | proved: SumOrder, DraftLoop |
| 12-bit weights come back unchanged | proved: RowWindow. Every value is also checked when they are built |
| several texts at once, each as if alone | proved if each text has its own state: Together. Tested by the gate |
| global attention in blocks | proved that one block changes nothing and every position is counted once: Blocks. Step sizes tested bit for bit at 4,865 tokens |
| output head screen with a temperature and noise | method proved, any noise: NoisyScreen. That drafting and kept caches change no sampled token: tests/sample_same.py, tests/chat.py |
| output head screen | method and error bound proved: NoLoss, SumError. The kernel's own error constants are argued in comments |
| attention, norms, controllers, one token or many | tested bit for bit |
| the engine computes the published model | tested against ref/, probes/results/LONG-ACCURACY.md |

The serial engine keeps separate keys and values for each visit. The
40 local visits [S] each attend to 1,024 positions [S] and keep up to 1,536 in a ring. The
8 global visits [S] keep the full sequence. Only cache addresses wrap.
Time order, relative distances, and the trace format stay the same.

Run the layout check from `engine/` without a model or GPU workload.

~~~sh
mkdir -p build
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift tests/kv_layout.swift -o build/kv-layout
build/kv-layout
~~~

Test local rotations and global history against the built Metal library
from the same directory. This uses the GPU without loading the model.
Rebuild the test and the Metal library after changing the prompt chunk
limit. The tests expect the specified window plus one maximum chunk and
exercise both sides of each wrap.

~~~sh
taskpolicy -b nice -n 19 swiftc -O -j 2 Weights.swift Profile.swift Table.swift Engine.swift Draft.swift Drafter.swift tests/kv_ring.swift -o build/kv-ring
../probes/harness/ixprobe kv-ring --lease gpu --repeat 1 -- build/kv-ring build/ix.metallib
~~~

The [prompt attention grid](../packets/E-LONG-GRID.md) uses 8 [S] groups per token
for chunks of at least 128 [S] tokens when the compact entry point is available.
Short chunks and older libraries keep the 24-group [S] layout. Both compute
the same query heads in the same order within each group.

Prompts run in chunks of up to 512 [S] tokens (fewer when a long context or less memory needs a smaller scratch buffer). Every stage serves the whole chunk before the next stage starts, and each token has
its own copy of the scratch regions. Chunk kernels (gemm_32, gemm_8, expert_*_16, expert_*_8) use Apple's 8x8 matrix instruction.
One-token kernels add in the same order, which is written down in kernels/common.h and measured in probes/chunk-mm. Attention is the exception: prompts use the matrix units (attention_matrix.metal), for any chunk size, and written tokens use the order of common.h.
So the chunk size must not change a single bit, but reading a token and writing it can differ in the last bits. `IX_EXACT=1` uses one order for both.
Check that after touching any kernel:

~~~sh
IX_CHUNK=1 build/ix state MODEL IDS a.bin && IX_CHUNK=256 build/ix state MODEL IDS b.bin && cmp a.bin b.bin
IX_CHUNK=1 build/ix state MODEL IDS a.bin && IX_CHUNK=512 build/ix state MODEL IDS c.bin && cmp a.bin c.bin
~~~

Use a prompt longer than 1,536 tokens too, so the local ring wraps. This is also the condition the drafting proof needs
(verify_eq_gen in lean/spec/IxSpec/NoLoss.lean). For the matrix products it is
proved: lean/spec/IxSpec/SumOrder.lean shows that grouping columns by 4 or by 8 gives the same value whatever the rounding, given two
measured facts (the matrix instruction is a left-to-right chain, the compiler keeps the written order). For experts it also needs
a * b + s to equal b * a + s, which f32 has except for the payload bits of a NaN. The same file proves the
index arithmetic of the draft undo, the chunk's cache rows and the expert tile table. That the rest of a chunk step (attention,
norms, controllers) equals one-token steps is tested only. The Lean loops are copied from the kernels by hand.

Copy drafting (Draft.swift): when the last 8 or more tokens already occurred earlier, generate checks up to 28 copied guesses in
one step and keeps those that equal the engine's own greedy picks. Tokens are the same with and without it (IX_DRAFT=0 turns it off).
Proved for any drafter: lean/spec/IxSpec/DraftLoop.lean models the caches as the rings they are, with the rows of rejected guesses
left in them, and shows that the decode loop prints exactly the tokens of plain decoding. It assumes that a step over several tokens equals
one-token steps (tested bit for bit), that each position reads only the rows in its window, that the GPU repeats itself, and that no step's token ids change before it ran. The Lean loop
is written by hand after main.swift.

Neural drafting (Drafter.swift, kernels/drafter.metal), off by default: IX_DRAFTER=path/to/DFlash2/model.safetensors. The RedHatAI and
the incoai file both work and are told apart by their tensor shapes. Any other file stops with an error. The shortlist table (build_drafter.py) is fitted
to one drafter: with the other's table the tokens stay the same, but more guesses are wrong. It guesses 7 tokens, the engine checks as many as its confidence justifies, and pauses it when it loses time. Tokens
stay the same. On Base the incoai drafter is about break-even on fresh text (probes/speculation/README.md).

Still open are top-p and top-k, and one pinned sum order shared with the reference (cspec).
