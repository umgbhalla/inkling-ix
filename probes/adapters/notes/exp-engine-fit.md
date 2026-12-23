# Runtime LoRA for the engine: where it goes, what it costs, how to test it

Label: exp-engine-fit. Design only. No engine code was changed, no GPU work was run.
[M] measured by me now on the CPU. [M-repo] measured earlier, read in the project's own files. [S] source with link. [E] estimate with arithmetic.
Line numbers are for commit b49f89a.

## Short answer

- It fits. The adapters touch only q, k, v and o. In this engine these are plain BF16 matrices (wq_du, wk_dv, wv_dv, wo_ud), not the 4-bit experts.
- **Run the adapter next to the base weights. Do not merge it into them.** The adapters are tiny: 0.15 to 0.22% of the weight norm [M]. In a BF16 merge 57 to 69% of the weights do not move at all, and 14 to 31% of the change is lost in the three adapters checked for that [M].
- Extra work per token: 26.7 million multiplications and 53 MB of reads [E]. That is small. The real cost is two more waiting points per layer run.
- Writing: 13.8 ms becomes about 14.5 ms, so about 72 becomes about 69 tokens/s [E]. Range 67 to 71.6. Reading: about 1 to 2% slower [E].
- With strength 0 the engine must take today's path, command for command. Then identical tokens follow from the design.
- Changing the adapter in the middle of a chat makes the cached chat wrong. The exact answer is to read the chat again.

Nothing here says that an adapter makes answers better on this engine. That needs task runs.

## 1. What is in the files

All six adapters have the same shapes: 192 tensors, F32, rank 32, 13,369,344 values [M]. All six configs say rank 32, alpha 64, no DoRA, no rsLoRA, so scale 2 [M].

| Matrix | A | B | Multiplications per layer run |
|---|---|---|---:|
| wq_du | 32 x 2,304 | 3,072 x 32 | 172,032 |
| wk_dv | 32 x 2,304 | 1,024 x 32 | 106,496 |
| wv_dv | 32 x 2,304 | 1,024 x 32 | 106,496 |
| wo_ud | 32 x 3,072 | 2,304 x 32 | 172,032 |
| Sum | | | 557,056 |

### Why not merge

The base weights already sit on the BF16 grid. A change smaller than half a grid step rounds back to the old weight. Measured over all 24 layers, change = 2BA:

| Adapter, range over q, k, v, o [M] | Size of change / size of weights | Weights that change at all | Error of the merged change | Part of the change that survives | Error for inputs the adapter listens to |
|---|---:|---:|---:|---:|---:|
| opencode | 0.19 to 0.20% | 38 to 40% | 59 to 63% | 80 to 83% | 20 to 23% |
| pi | 0.15 to 0.16% | 31 to 34% | 65 to 70% | 69 to 76% | 28 to 32% |
| codex | 0.21 to 0.22% | 41 to 43% | 56 to 60% | 83 to 86% | 17 to 19% |
| hermes | 0.18 to 0.19% | 37 to 38% | 60 to 65% | not run | not run |
| omp | 0.18 to 0.20% | 37 to 39% | 58 to 64% | not run | not run |
| dsh | 0.15 to 0.16% | 33 to 34% | 65 to 69% | not run | not run |

"Error" is the size of (merged change - true change) / true change. "Survives" is the projection of the merged change on the true one. "Inputs the adapter listens to" are inputs in the span of the rows of A.
So a BF16 merge is a weaker and noisier adapter. **How much that hurts answers is not measured.** It may be little: the error is spread over many directions.
The opencode card merges with dtype bfloat16 too [S https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted]. The same rounding should apply there if its base weights equal ours [E]. I did not compare the two bases.

Storing A and B in BF16 is fine: it moves the change by only 0.24% of its size [M]. Rounding small factors is harmless, rounding the sum is not.

A merge would cost no speed. The 12-bit packing survives it: for opencode the packed rows of q go from 61,486 to 61,250 of 73,728, and k, v, o move by less than 0.4% [M]. A merged copy of the four matrices is 906 MB raw [E: 24 x (5,120 x 2,304 + 2,304 x 3,072) x 2 bytes]. It cannot have a strength per loop pass, because the three passes share one matrix. Keep it as a named "fast, lossy" option at most.

## 2. The rule for the arithmetic

For each adapted matrix, in layer run v:

    y = bf( W x + sum over adapters i of s[i][v] * ( B_i (A_i x) ) )

- W x is today's sum in today's order, kept in f32. The kernels already have the switch: round = 0 (gemv, Engine.swift:342).
- A_i x stays f32. B_i (A_i x) stays f32. **One** rounding, at the end.
- s = strength x alpha / r. The factor alpha / r is 2 here.
- Each adapter has its own sum. Then they are added in slot order, with fma(s, d, y). An adapter with strength 0 is skipped, not added.

Why one rounding: BF16 has 8 significant bits, so a grid step is 0.4 to 0.8% of a value. The whole change is about 0.2% of the weights. Rounding W x first would add noise of the same order as the change [E].
PEFT computes result + lora_B(lora_A(x)) * scaling on a base result that already has its output type [S https://raw.githubusercontent.com/huggingface/peft/main/src/peft/tuners/lora/layer.py]. In BF16 that rounds more often. So our bits will differ from PEFT, as they already differ from the CUDA engines. Test the distance, do not claim equality.

## 3. Exact places in the code

| Place | Today | Change |
|---|---|---|
| New file engine/Adapter.swift | none | Load, check, convert F32 to BF16, own one buffer per adapter |
| New file engine/kernels/lora.metal | none | Three small kernels, section 4. build.sh:9 compiles every .metal file by itself |
| build.sh:16 | lists the Swift files by name | Add Adapter.swift. The test build lines in engine/README.md:85 and :96 too |
| Engine.swift:86-102 | engine state | Add adapters and strength[adapter][48] |
| Engine.swift:134-142 | scratch regions | Add la (3 x 32 per adapter), lo (32 per adapter), ld (7,424, for chunks) |
| Engine.swift:342-371 | gemv finds the matrix by name | Split off a version that takes a buffer reference, for A and for B in chunks. Base calls stay |
| Engine.swift:426-437 | q, k, v, rel, gate, sink run side by side | If run v is adapted: q, k, v with round false, and A for q, k, v in the same stage. After line 437: the up stage, then a barrier |
| Engine.swift:444-457 | one token: fused wo_ud + conv | If adapted: plain wo_ud into wo with round false, next to A for o. Then lora_up_conv. Otherwise the fused kernels stay |
| Engine.swift:612-618 | chunk: wo_ud, conv, save | Add A next to line 613. Add up and add before the conv at 615 |
| Engine.swift:558-568 | several texts at once | Same change. First version: one adapter for all texts, refuse a mix |
| Engine.swift:745-750 | steps encoded ahead of time | No change, but they hold the old strengths. Drop them at a switch |
| Writer.swift:40-68 | reset and read | Add use(adapter, strengths) |
| Chat.swift:28-44 | turn, more, reset | Add the command adapter |
| main.swift:21-40, 74-79, 96 | options and engine setup | Add --adapter FILE and --strength. Repeatable |
| engine/ix.py:35-61, chat.py, cli/bridge.py | front ends | Pass the options on |

What needs no change, from reading the code:
- attention_all, attention_blocks, kv_store, query. They read qraw, kraw and vraw after the new stage, so the caches and the conv history get the adapted values.
- The relative bias, gate, sink, router, experts, controllers. The adapters do not touch them.
- The output head and its 5-bit table. The check covers only unembed.weight (Engine.swift:180-193), which no adapter changes.
- The 12-bit table (Table.swift:41-72). It stays the base table.

### A trap: do not reuse the one-token kernel for B

B has 32 columns. gemv, wo_conv, row_gemv and gemm_thin give each of 16 lanes its own block of 16 columns and always read the first round (common.h:43-47, dense.metal:58-70). With 32 columns, lanes 2 to 15 would read past the end of the row and of the input. **Wrong results, no error.**
A is safe: 2,304 and 3,072 are multiples of 256. gemm_8, gemm_step and gemm_prompt8/32 are safe for 32 columns, because their loop starts at p x 16 and stops at the column count (dense.metal:34, :95).
Add a precondition cols % 256 == 0 in front of the lane kernels.

## 4. The kernels

**lora_up**, one token. One dispatch for q, k and v: the regions qraw, kraw, vraw lie next to each other in scratch (3,072 + 1,024 + 1,024 floats, sizes are multiples of 256 bytes), so the output is one run of 5,120 rows. Each row picks its own 32 inputs.

    // two chains of 16 columns, then their sum: the order of common.h with 32 columns
    float p0 = 0, p1 = 0;
    for (c = 0; c < 16; c++) { p0 = fma(a[c], B[row][c], p0); p1 = fma(a[c + 16], B[row][c + 16], p1); }
    float d = (0 + p0) + p1;
    y[row] = bf(fma(s, d, y[row]));      // bf only after the last adapter

**lora_up_conv**, one token. The same for o, then the ring write and conv4 exactly as in wo_conv (attention.metal:324-329).

**lora_add**, chunks. First gemm with B, round 0, into ld. Then y = bf(fma(s, ld, y)) per value. gemm with 32 columns adds the same two chains, so one token and a chunk should give the same bits. That follows the proved order (SumOrder.lean, one_token_eq_chunk) and the two measured facts it rests on. It still needs the byte test.

A for q, k and v: store the three as one 96 x 2,304 block. In 20 of the 48 layer runs all three read the same input (Engine.swift:399-400), so one gemv of 96 rows does it. In the other 28 use three gemvs of 32 rows.

## 5. Cost per token [E]

Known: 13.8 ms per step, 510 GB/s, one adapter in BF16.

| | Arithmetic | Result |
|---|---|---:|
| Multiplications | 557,056 x 48 | 26.7 million |
| Share of today's attention matrices | 557,056 / 26.9 million | 2.1% |
| Weight reads | 26.7 million x 2 bytes | 53.5 MB |
| Time for those reads | 53.5 MB / 510 GB/s | 0.105 ms |
| Added stages | 2 per layer run x 48 | 96 |
| Added dispatches | 20 runs x 4 + 28 runs x 6 | 248 |

What a stage costs is the open point. The project has three numbers [M-repo]:
- Removing 96 barriers and some launches once saved only 0.05 ms (probes/results/ENGINE-ATTENTION-BARRIER.md).
- A barrier in an empty test costs 3.0 us (same file).
- The smallest real stages, pair_norm and controller_up, take 6.1 to 6.5 us each (probes/results/ENGINE-ATTN-OPT.md).

| Case | Added ms | Step | Tokens/s | Loss |
|---|---:|---:|---:|---:|
| Good: stages hide under other work | 0.105 + 0.05 | 13.96 | 71.6 | 1% |
| **Expected: 96 stages at 6.3 us** | 0.105 + 0.60 | 14.51 | 68.9 | 5% |
| Bad: also a third stage per run and the lost conv fusion | 0.105 + 0.90 + 0.17 | 14.98 | 66.8 | 8% |

Base: 1,000 / 13.8 = 72.5 tokens/s.
A later step can win part of it back: do the B product for q, k and v inside attention_all. It has 21 buffers in use. That saves 48 stages, about 0.3 ms [E].

**Reading, 256 tokens per step.** Today 256 / 636 = 402 ms. Matrix work: 26.7 million x 2 x 256 / 10.4 TFLOPS = 1.3 ms. The add step moves 7,424 x 256 x 48 x 12 bytes = 1.1 GB, 2.1 ms. Four added stages per run: 192 x 6 to 15 us = 1.2 to 2.9 ms. Sum 4.6 to 6.3 ms, so 1.1 to 1.6% [E]: about 626 to 629 tokens/s.
**A check step of 8 tokens**, about 34 ms today: plus 192 x 6.3 us = 1.2 ms, about 4% [E].
CPU time to encode 248 more dispatches is not measured. Plain writing encodes one step while another runs, so it should be hidden.

## 6. Exactness rules

1. **Strength 0 is a branch in the encoder, not a multiplication by 0.** If every strength of run v is 0, run v encodes exactly today's kernels, with the fused wo_conv. If all 48 are 0, the whole step is today's step. This also covers odd cases such as infinities in a broken adapter.
2. The same holds for "no adapter loaded". The new scratch regions move offsets, not values. On very long rooms they can lower the chunk size (Engine.swift:145), which by design changes no bit.
3. One token, chunks of any size and checked guesses give the same bits, with the adapter on.
4. Strengths are fixed for the whole life of a cached text, or the text is read again.
5. Same adapter file, strengths, text, seed: same tokens. The noise depends only on token, position and seed.
6. **What level it has.** Relative to "base + adapter in our rounding" it can be L1. Relative to the base model it is another model. Name adapter, file hash and all strengths in every saved result.

## 7. The drafter

- **Correctness: not touched.** A guess is kept only if it equals the engine's own pick (Writer.swift:78-81), and that pick comes from the adapted engine. The proof (DraftLoop) is for any step function, as long as it is the same one for the whole text.
- The drafter reads hidden states after runs 4, 22, 40 (incoai) or the embedding, 40, 41, 46 (RedHatAI), and the last state (Drafter.swift:29-32). With an adapter these are adapted states. The drafter has never seen them.
- So fewer guesses may be right. How many is **not measured**. The change is small in weights, but that does not prove a small change in guesses.
- DraftPace pauses the drafter when it loses time (Writer.swift:141, Draft.swift:90-97). Its table of hit rates was fitted without an adapter. Measure hit rates per adapter before changing the table. No drafter training.
- Copying earlier text is unaffected, and coding agents repeat a lot of text. That gain should stay [E].

## 8. Hot switching and the cached chat

Loaded adapters are cheap: 26.7 MB each in BF16 [E: 13.37 million x 2]. All six take 160 MB. Switching the pointer is free. The cached chat is the problem: keys, values, conv history and drafter features were all made with the old adapter.

Order at a switch: finish running steps, drop encoded steps, set the adapter, fix the cache, reset the pace of the drafter. Writer.write already leaves nothing running and nothing encoded (Writer.swift:159-161), so a switch between answers is safe. Never switch inside an answer.

| Way | Tokens | Cost |
|---|---|---|
| **A. Read the chat again.** Default | Exactly as if the chat had always used the new adapter | 8,000 tokens 12.6 s, 16,384 tokens 25.8 s, 131,072 tokens at least 206 s [E: / 636; long texts read slower] |
| **B. One cache per adapter** | Also exact | Switching back reads only the new tokens. Memory below |
| **C. Keep the old cache, use the new adapter from here on** | Not equal to any single adapter. L4 | Free. Only with a clear flag, never by default |

For A: keep a copy of the token ids, reset, read. reset() empties the text and the copy index, so take the ids first.

For B, the engine already has lanes (Engine.swift:93-96). Per lane [E]:

| Room | Local rings | Whole-text keys and values | Conv history | Sum |
|---:|---:|---:|---:|---:|
| 16,384 | 210 MB | 537 MB | 57 MB | 0.80 GB |
| 131,072 | 210 MB | 4.29 GB | 57 MB | 4.56 GB |

Open work for B: Writer uses lane 0 only. The drafter has a single cache and a ring of 512 features, so after a lane switch its past is gone. Give it a cache per lane, or read the last 1,024 or 2,048 tokens again for it.

A shared system prompt does not help: the adapters are active from the first token, so nothing before it can be shared between two adapters. Turning the adapter on only after the system prompt would share it, but the adapters were not trained that way as far as the cards I read say. That is L4 and needs task runs.

## 9. A strength per loop pass

Cheap and natural here. A and B are the same for the three passes, only the number s changes. Each pass has its own keys, values and history (one set per run v), so nothing mixes.

    v 0-5: before the loop    v 6-17: pass 1    v 18-29: pass 2    v 30-41: pass 3    v 42-47: after the loop

- Keep a table of 48 numbers per adapter. User form: --strength 1 or --strength pre,p1,p2,p3,post.
- Pass strength 0 skips the work of that pass: 12 of 48 runs, a quarter of the added cost [E].
- Any change of the table is a switch: read the chat again.
- It is a research knob. The adapters were trained at strength 1 in all passes, as far as the opencode card says. Other values may be worse. Test 1,1,1 first, then turn off one pass at a time.

## 10. Several adapters at once

- Compute each adapter by itself, add in slot order. This is the plain weighted sum of the changes.
- Cost: reads grow by 53.5 MB or 0.105 ms each. The stages are shared: put all A products in one stage and all adapters into one up kernel. Three adapters: about 14.7 ms, 68 tokens/s [E: 14.51 + 0.21].
- A fixed blend can be one adapter of rank 32 x n, or be cut back to rank 32 offline. The cut loses something, so it is L4.
- Two adapters at strength 1 make a change that neither training run ever saw. Start with strengths that sum to 1.
- The better default for coding agents is one adapter, chosen by which agent is talking.

## 11. Loading safely

Weights.swift can already read these names with prefix base_model.model.model.llm. but it does not check types or bounds. The adapter loader must:
- accept only safetensors, check every offset against the file size, and require exactly 192 tensors with the shapes above;
- accept F32 or BF16, refuse NaN and infinity;
- read adapter_config.json and refuse what it does not support: DoRA, rsLoRA, bias, rank or alpha patterns, modules_to_save, activation tokens, a rank other than 32 in version 1;
- refuse adapters with expert tensors with a clear message. nakranivaibhav's includes experts. Never load only a part in silence.

## 12. Tests

| # | Test | Must hold |
|---|---|---|
| 1 | Loader on all six files, and on broken copies: cut short, wrong shape, bad offset, NaN | Loads six, refuses the rest |
| 2 | Kernel test: random A, B, x against a CPU twin with the same rounding | Same bits |
| 3 | B with 32 columns next to guard values | No read past the end |
| 4 | Strength 0 against no adapter: trace, ix state and 128 tokens, greedy and sampled | Byte-identical |
| 5 | Test-only switch that forces the new kernels with s = 0 | Same values as the base. Tests the new path itself |
| 6 | ix state with IX_CHUNK 1, 7, 29, 256, adapter on, text over 1,280 tokens and one over 4,096 | Byte-identical |
| 7 | Drafting off, copying, neural drafter, adapter on | Same tokens |
| 8 | Switch A to B by reading again, against a fresh start with B | Same tokens. The rows that are still read are equal |
| 9 | A to B and back with kept lanes | Same tokens as never leaving A |
| 10 | Pass table: 1,1,1,1,1 against --strength 1. One pass at 0: runs before that pass are unchanged | Equal |
| 11 | Two adapters, one at 0, against the other alone | Byte-identical |
| 12 | The same adapter in two slots at 0.5 against once at 1 | Close, not equal |
| 13 | Extend ref/ixref/model.py with the change and run check.py | Errors in the range of the base run |
| 14 | Next-token scores against vLLM or PEFT on the same text, if a machine is available | Report the distance |
| 15 | Speed: paired runs, base and adapter in turn, short and long text | Writing at least 66.8 tokens/s, reading at most 3% slower |
| 16 | Drafter: share of guesses kept, per adapter against base | Report |
| 17 | Quality: the same tasks in the matching agent, base and adapter, several attempts each | The only test that says whether it helps |

## 13. Build order

1. Loader, CPU twin, tests 1 to 3. No model run needed.
2. One token only: the stage for q, k, v and the split o path. Tests 4, 5, 13.
3. **First gate: speed.** If a step is over 15.0 ms, fold the q, k, v up step into attention_all before going on.
4. Chunks and checked guesses. Tests 6, 7.
5. --adapter and --strength, the chat command, switching by reading again. Test 8.
6. Loss and small task checks with the opencode adapter (test 17, small). **Second gate: stop here if it does not help.**
7. The table per pass and several adapters. Tests 10 to 12.
8. One cache per adapter, with the drafter. Test 9.
9. Later: experts in adapters, mixed adapters in together, the lossy merged copy.

For use inside opencode the engine also needs an HTTP interface in the OpenAI style with tool calls. I saw none in the file list. That is a separate job, and without it the adapter cannot be used by the agent it was trained for.

## 14. Limits

- **Closeness in weights is not quality in use.** The rounding errors above are about matrices. No answer was scored.
- All speeds with an adapter are estimates. The cost of a small stage inside this engine is the largest unknown.
- Our experts are 4-bit and 8-bit. I did not check which precision the adapters were trained against. The gain may differ here.
- The card's gain, 47.1 to 64.7% on 51 tasks, is one attempt per task, with a 95% interval of 17.6 +- 13.1 points. On Terminal-Bench 2.1 the difference was not significant [S, same card].
- The merge numbers compare against our local base file. Q8_0 and other merged files were not measured.
- Survival and in-span errors were computed for opencode, pi and codex only. The packing check was run for opencode only.
- The kernel sketches were not compiled.

## Files

- Report: /path/to/adapters/out/exp-engine-fit.md
- Shapes: /path/to/adapters/out/exp-engine-fit-shapes.py
- Merge rounding: /path/to/adapters/out/exp-engine-fit-merge.py and /path/to/adapters/out/exp-engine-fit-merge2.py
