# D-INSTRUCT-ACC: does the engine lose accuracy on Instruct?

Status: plan, no model run. Reviewed by ix-astra and ix-opus, their points are in. **Every rule and mark below is fixed before any result exists.**
[M] measured or counted, [S] from a source, [E] estimated. Base, for comparison: −0.0030 ± 0.0064 nats on 1,600 tokens [M].

- **Part 0, a look:** do we pick the tokens that somebody else's engine picked?
- **Part 1, the gate:** on the same text, is our loss higher than that of the slow CPU reference in ref/?

## The text

[Published answers](https://huggingface.co/datasets/tarat122/inkling-selfspec-p1-traces/tree/8d3218589e9c76556a8e171009dae4b2493ee842) of the stock Instruct model, 1,237 rows, all greedy,
effort high [M]. HF Transformers wrote them, in bf16 [S, [script](https://github.com/TarunTomar122/halo/blob/0acf7bf8101a2203262f89600dba02acfc43621b/scripts/benchmarks/inkling2_elastic_eval.py#L441-L463)].
Batch size, versions, and GPU or CPU are not recorded. Rows were kept only if the answer passed a check [S].

**Why not our own chats:** a greedy answer consists of the favourite tokens of the engine that wrote it. On our own text we would win by construction.

**Token ids:** the file holds text. Rendered with the official template (effort high, no generation prompt) and turned into ids, all 1,237 rows have exactly the published count [M].
The template adds a stop token 200006 at the end. The model did not write it, so it is never scored.

**Order:** file p1_traces_1024.jsonl, sha256 e738ebf5…a576, sorted by sha256 of the row id. We store ids of rows and this rule, not the texts: their licences are mixed.

| Rows in that order | Use |
|---|---|
| 1 to 200 | part 0, each alone with its own question: 63,400 thinking and 13,476 answer tokens scored [M] |
| 201 to 216 | control for part 0: 5,917 thinking and 1,028 answer tokens [M] |
| 1 to 58 | part 1, chained into 12 chats |

## Part 0: our top token against HF

We feed their tokens and look at every token the model wrote. The 6 format tokens per row are counted apart. If our top token is not theirs, the *gap* is our logit for ours minus our logit for theirs, after the cap.

**Not a repeat.** Earlier work wrote two of these answers freely. They split at tokens 43 and 30 [M], and after a split nothing can be compared.

A **large flip** has a gap above 1.0: we find their token less than 1/e as likely as ours. The 1.0 is chosen for that meaning, it is not a proven bound.

**HF does not compute what we compute** [S, found by ix-astra]. So flips are expected, and part 0 is **a look, not a gate**:

| | HF Transformers [v5.24.1](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/models/inkling2_loop/modeling_inkling2_loop.py#L785-L807) | ref/ and our engine |
|---|---|---|
| Inputs of both expert matrices | bf16 | rounded to NVFP4 or MXFP8 |
| Expert weights | unpacked, then bf16 [S, core_model_loading.py 792 to 815] | as stored |
| Weight of an expert | after the second matrix | before it |
| Attention weights, scores of the head | rounded to bf16 | f32 |

The official serving code does it our way: SGLang rounds the inputs of both matrices and applies the expert's weight before the second one
(refsrc/sglang/inkling2_moe.py, lines 419, 684 to 701, and 775 to 793) [S]. The checkpoint asks for it too, for both matrices in all 24 layers
([hf_quant_config.json](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9/hf_quant_config.json#L1092)) [S]. So a flip against HF does not say who is closer to the official model.

1. **Expected flips, first.** On rows 201 to 216, ref/ as it is against ref/ with the HF arithmetic of the table (ref/hf_style.py, the normal ref/ is untouched). Same count, same gap.
   Written down before any comparison with HF's tokens. The version and the expert path of the original run are unknown, so this is the size to expect, not a bound.
   One known gap: HF's default path, grouped_mm, adds the experts in another order than our copy of its fallback [S].
2. **Found flips.** Our engine against HF's tokens on rows 1 to 200. Reported: all flips and large flips, thinking and answer apart, next to the expected ones, with 95% limits.
   Each limit is the wider of two: one with the error computed over rows, and the binomial one. The second treats tokens as independent, so it only describes.
3. **We look for the cause if** the lower limit found is above the upper limit expected, or if one row has 5 large flips or more. Every large flip is listed.
   First suspects: the unrecorded settings of the HF run, then our engine. Otherwise we say: no excess found by this check. That is not a proof, and explains no single flip.
   With 16 control rows the limits are wide, so only a clear excess shows. The two sets of rows also differ in their mix of tasks.
4. **Can it see a mistake at all?** A copy of the engine with every relative distance in attention off by one must trip rule 3. If not, the look is too weak, and we say so.

## Part 1: loss against ref/

No row is longer than 1,023 tokens with its question [M], so rows are chained as turns of one chat: 12 chats, each closed at 2,000 tokens or more, 27,439 tokens in all, the longest 2,544 [M].
**This tests long positions, not real conversations:** the questions have nothing to do with each other. Old stop tokens stay in the text but are not scored.

The hidden state at position j predicts token j + 1. Groups go by **j**, the position that does the reading.

| Scored tokens [M] | j below 1,024 | j from 1,024: window slides | of these from 1,280: ring wraps |
|---|---:|---:|---:|
| Thinking | 8,128 | 9,794 | 7,480 |
| Answer | 1,010 | 2,853 | 2,592 |

Every chat has at least 27 tokens in every group [M]. Questions and format tokens are not scored.

**What is estimated:** excess loss = (sum of engine loss − reference loss) / tokens, all chats pooled. The error is by chat: with d the sum of one chat, n its tokens and m the pooled mean,
the residual is d − m·n, and SE² = 12/11 · Σ residual² / (Σ n)². Limits use t with 11 degrees of freedom, 1.796.

**Marks:**

1. **Loss:** in each of the four groups the one-sided upper 95% limit is at most **0.02 nats**. Mean above 0.02: fail. Mean below, limit above: **not decided**, never "passed".
2. **Distance:** by chat, KL(reference, engine) − KL(reference, engine in the other order of additions). Its upper 95% limit is at most **0.01 nats**, over all scored tokens.
   Needed because greedy text is easy to predict, and its loss alone could hide damage. Both KL values are reported. Their ratio only for information, and not at all if the lower one is under 0.001.
3. Every value is finite.

From 1,280 is reported like the groups, without a verdict of its own.

**The other order of additions:** the one used for Base, large NVFP4 expert tiles in blocks of 16 columns instead of 8. The patch is committed before the first run. It counts only if the hidden states really differ in every chat.

**Two broken copies,** also committed first. For each we record that the live keys and values changed, and the first position that differs.

| Copy | Fault | Rule |
|---|---|---|
| A, lasting | after the ring wraps, local attention reads every key one row off, among keys in use | from 1,280 on it must miss mark 1 or mark 2, applied to that part alone. If it does not, the test is too weak |
| B, single | one key row of one visit in use, overwritten once | no rule: shows how small a fault we can still see |

**How many chats?** Decided once, before ref/ runs, from the spread between our two orders of additions, which only stands in for the real spread. Take the smallest of 12, 18 or 24 chats where 1.796 · 1.5 · SE is at most
0.01 in all four groups. If even 24 is not enough, run 24 and expect "not decided". **No chat is added after a loss against ref/ is known.** With more chats the factor 12/11, the t value and the rows used follow from the same rules.

## What is ready

- **Part 0 tool: engine/top1.py** makes the ids, runs both sides, and writes the report. Tested on made-up data only, planted flips are found [M].
  Each result notes the rows, weights, tables and code it was made from, and other ones are refused. It scores hidden states with one head on the CPU, not the GPU's output. On the real file it makes 200 + 16 rows with the published counts [M].
- **ref/ loads Instruct as it is.** Its tensors have the same names, types and shapes as in Base [M]. For part 1 it needs `--ids FILE`.
- `ix hidden` gives the engine's side, 9 kB per token. A new script reads both sides in small blocks. engine/loss.py would need a full trace of 2.7 MB per token.
- Both sides are scored with one head on the CPU. So this judges the hidden state, **not the GPU's output head**, which has its own tests.

## Order and cost, all [E]

1. CPU: the control of part 0, twice 9,173 tokens, about 2 hours. Write down the expected flips.
2. GPU: part 0, 200 rows, the engine and its broken copy, about 10 minutes with loading, in short groups with pauses.
3. GPU: part 1, engine, other order and both broken copies, a few minutes. Fix the number of chats.
4. CPU: ref/ on 12 chats, about 16 minutes each, 3 hours in all, 6 for 24 chats. No loss is computed before the last one is done.

CPU work runs on the E-cores: nice 19, 2 threads, CPU lease, one file per row or chat, so it can stop and go on. It pauses when the heat leaves nominal. Times come from 660 s for 1,600 tokens.

## What this does not show

- **Part 1 cannot see a mistake that ref/ and the engine share,** since both are ours. Part 0 can, but only a large one that changes the top token, and only up to 1,023 tokens: no sliding window, no ring.
- Anything past about 2,700 tokens: attention in blocks starts at 4,096, a change of scale at 8,192. Nor other languages, tools, or how good the answers are.

**To close that gap** we need full probabilities from code that is not ours, on the same ids. SGLang gives them: a rented CUDA GPU with 32 GB (it runs on one RTX 5090 [S]), 1 to 2 hours [E]. It costs money, so it needs the user's
budget. No price was looked up. llama.cpp on this Mac is free, a 17.6 GB download [S], but its file has an 8-bit attention and output head. It finds a big misreading, not 0.02 nats.
