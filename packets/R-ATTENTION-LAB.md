# R-ATTENTION-LAB: find where the time goes, and take it back

~~~text
id:         R-ATTENTION-LAB
track:      T-METAL
module:     probes/attention-lab
status:     closed (stopped, not in the engine: probes/attention-lab/RESULTS.md)
owner:      ix-metal
depends:    spec/21-prompt-attention.md, probes/attention-share
produces:   Isolated kernels with timings, and a ranked list of what is worth building
ladder:     Lane A keeps every bit. Lane B may change rounding, stays a probe, and is marked so.
acceptance: Every claim has a control, both run orders, and a stop test that was written before the run.
branch:     pk/R-ATTENTION-LAB (own worktree)
~~~

## Goal

Attention and its cache take 15 ms of a 256-token prompt step at the start of a text and 91 ms with a full window [M, ix-astra]. The useful arithmetic needs about 16 ms at 10.4 TFLOPS [E]. **Get the 91 ms to 40 or less.**

Work until every lane has a result or hit its stop test. After each result post one line on trochia, then start the next item. Do not wait for an answer unless you need a decision.

## Known already, do not repeat

- Sharing key and value reads between 2 or 4 tokens: 23 to 146% slower at position 1,280 [M].
- Reading only 16 KB of keys instead of the window: 1.7% slower, so far reads are not the limit of a local visit [M].
- Not separated yet: instruction rate, sum across lanes, exponentials, score stores, barriers, nearest memory.
- Unrolling by 8 was rejected before for short texts. See probes/results/climb.jsonl.

## Lane A: where do 1,571 us per local visit go?

Take `attention_chunk` and remove one thing at a time, like probes/attention-share/narrow.metal does. Wrong results are fine here, only time counts. Keep the compiler from dropping the rest.

1. No exponential. 2. No score store and load. 3. No `simd_sum`, keep the lane's own part. 4. No weighted sum of values. 5. No bias. 6. Scores in threadgroup memory instead of a buffer.

Give one table: part, time saved, share of the total. The parts will not add up exactly. Say by how much.
Then build same-bit versions of the largest two parts.

## Lane B: matrix units

One isolated kernel: blocks of queries of one key head against blocks of keys, fp32 queries, BF16 keys, then the same for values. 256 tokens x 3 heads share one key head. Try 8, 16 and 32 queries per SIMD group and 1, 2, 4 and 8 chains.
Tie chains to absolute key positions. A key outside a token's window gets weight 0.
**Stop:** if the best shape is not at least 1.5 times as fast as `attention_chunk` at position 1,280.
ix-lean does the proof and the loss test only if it wins.

## Lane C: small stages of a written token

Norms 1.435, routing 0.790, controllers 0.764 ms of about 15 ms [M, instrumented]. They hold little arithmetic. Find what they wait for. Propose same-bit fusions, each with an isolated timing.
**Stop:** under 0.1 ms saved per token.

## Lane D: the first call

It costs 178 ms extra, once per process [M]. Split it: pipeline creation, first touch of the weights, residency, shader compilation. Propose a fix that keeps the disk quiet.

## Lane E: reading

Public Metal kernels for attention and mixture of experts on Apple chips: what do they do that we do not? Use source code, issues and discussions. Quote file and commit. Never put local paths, user names, project names or emails into a search or a request.

## Rules

- Original weights only. No lossy weights, no drafter training, no guessing.
- No edits to engine/ or main. No merges. Commit and push your own branch.
- GPU and long CPU work only through probes/harness/ixprobe with a lease, after `bash scripts/budget.sh` says ok. WAIT means wait. Short runs only.
- ix-astra has priority on the GPU. It is timing packed weights with the new expert kernels, and it owns the barrier study.
- Use rg, never grep or find. Label numbers [M], [S] or [E].
- No sudo, no system settings, no SIP changes.
- A negative result is a result. Write it down and go on.

## Who does what

| Agent | Now |
|---|---|
| ix-metal | this packet |
| ix-astra | packed weights and expert kernels in one test program, barriers, referee for surprising timings |
| ix-lean | checker for the packed kernels, Lean, loss tests |
