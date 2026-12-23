# Sampling cost of RedHat guesses — probe plan (no engine edit)

Goal: measure how many RedHat drafter guesses survive target Gumbel sampling at T=0, 0.7, 1.0
on the 14 Instruct prompts (he0-3, mt121-130; 128 generated tokens each, matching probes/instruct),
for two drafter policies, then price tok/s with existing round times.

## Target sampling (deterministic by prefix, seed, position)
- Fixed seed 12345, noise per absolute token position `pos` (position of the token being picked;
  prompt length P for the first generated token).
- Full 200,058 real-vocab logits from exact bf16 unembed (probes/metal-undoc/head_screen.metal
  `head_baseline` / `head_baseline_final`), not the 5-bit greedy shortlist.
- T=0: argmax raw logits.
- T=0.7/1.0: `argmax_row( 30*tanh(logit_row/30)/T + gumbel(row,pos,seed) )`, same gumbel_noise
  formula already checked 471/471 in head_screen_probe (seed=12345).
- Target trajectory: process Instruct prompt once, then generate 128 tokens one at a time by this
  rule, with Engine + RedHat drafter attached so drafter features are kept correctly.

## Drafter (RedHat, engine/Drafter.swift copy only to expose shortlist)
- At each generated position n (before processing token x_n), run RedHat once and record the 7
  slots' 16 shortlist candidate ids, exact unary logits, and the 256-float selector code per slot.
- Way A (current): greedy chain; each slot picks argmax selector logit, feeds picked id as previous.
- Way B (M2 shared noise): same selector logits, score = selector_logit/T + gumbel(candidate_id,
  pos=n+1+slot, seed); argmax among the 16 candidates; feed picked id as previous.
  (Temperature applied to drafter logits too; raw-logit-noise variant can be replayed offline.)

## Dump (per prompt x T x seed)
- `traj.bin`: uint32 token ids P+128 (prompt + generated target trajectory).
- `cand.bin`: per position n=P..P+N-2: for 7 slots, 16 candidate ids (uint32), 16 unary logits
  (f32), 256 selector code floats (f32). Prompt name/length, T, seed, model/drafter paths+sha256,
  seed, fallback count, chosen!=top1 count in a small JSON header.
- Replay script reads cand.bin + traj.bin + RedHat codebooks (`candidate_selector.{predecessor,
  successor}_codebook`, bf16 [201024,256]) to recompute selector scores and both chains offline.

## Kept guesses per round
- Simulate actual rounds along each sampled trajectory: anchor n starts at P (first generated
  token), propose up to 7 guesses from that position's recorded drafter data, count consecutive
  guesses equal to target trajectory x[n+1..], advance n by kept+1 until N tokens.
- Report per T and way: rounds, mean kept guesses/round, tokens/round=1+kept, distribution, plus
  kept per prompt (code vs chat split); T=0 also checks our replayed way A equals greedy.
- tok/s [E] with measured times: RedHat draft 2.45 ms + Instruct check width 8 cost 35.29 ms
  (C[7] from two_drafters / steps.swift); also give 37.56 ms measured he0 round and width-priced
  tokens/round; note pacing not applied.

## Runs
- CPU: build probe from main 08b67cf sources under --lease cpu,mem; RedHat draft_head from
  ../inkling-ix-REDHAT/engine/build-redhat/draft_head.bin; head table from build-instruct.
- GPU after baton: one run per T (or per prompt if heat rises), ~30-40 s GPU each, clean=1 under
  ixprobe, budget.sh between, 15 min max. No engine edits.

## Review fixes (ix-astra #923), built in build7 (CPU clean=1)
- Stock way A: copied drafter.metal `draft_pick` now also dumps the exact 7x16 shortlist ids and
  post-reduction selector scores for the greedy chain; stock picks/confidences are saved for every anchor.
- Way B is computed in Metal on the same candidates with the same per-lane reduction as `draft_pick`:
  `draft_pick_noisy` adds `gumbel_noise(candidate_id, n+1+slot, seed)` to `selector_score/T` and chains
  the picked id. It dumps 7x16 scores and the exact per-candidate float G; replay asserts both A and B
  picks from the dumped scores/G. No CPU selector arithmetic is used.
- Target full scores use stock `head_dot`/`dense_chain` order (`head_baseline_final_stock`), not the
  earlier 64-lane baseline. `probe_gumbel_slots` checks sample_head G equals drafter G bit-for-bit on
  all 7x16 candidates at every anchor; mismatch dies.
- Replay terminal accounting: at anchor n, remaining R tokens after anchor, k=min(7,R-1), emit 1+matched,
  never past R; tail rounds (k<7) and k=0 plain steps priced separately. Reports slot-1 (first guess)
  shortlist coverage, P(match|present), per-prompt paired gains. One shared seed 12345 is a paired
  pilot, not 14 independent draws. No copy or pacing adaptation; fixed-width modeled cost.
- GPU plan: one prompt per short leased run (~2-3 s GPU each), 14 prompts x 3 T; pause/budget between.
