# ENGINE-BANKRES — fused bank attn_res pair + wo_conv unroll test [M]

Date: 2026-12-22. Owner: ix-metal. Branch `pk/E-BANKRES` on `caa8535`.
Both variants reverted; no engine source change in this commit (negative results documented).

## 1. Fused bank attn_res pair (main + kv queries): rejected [M]
- Replaced the two back-to-back `attn_res(bank, main_queries, 2, msg)` +
  `attn_res(bank, kv_queries, 2, msg+2H)` calls (24 bank visits/token) with one
  `attn_res_bank` kernel computing 4 queries over the same source slots: shared source loads and
  rstd, `float4 partA` + `float2 partB` shared sums, per-query componentwise softmax preserving
  exact arithmetic order.
- Gate: full 26-token trace **byte-identical** (`TRACE_IDENTICAL=0`, clean run
  `METAL-perf2-engine-bank-trace`), 128/128 IDs match.
- **Slower** in clean paired A/B (`METAL-perf2-engine-bank-ab`, BASE/NEW/NEW/BASE):
  base `caa8535` 65.5 / 65.8 tok/s (15.24 / 15.19 ms GPU) vs fused 64.8 / 65.1 tok/s
  (15.40 / 15.34 ms) = **-0.7 tok/s, +0.13 ms/token**.
- Profile (`METAL-perf2-engine-bank-profile`): remaining `attn_res` 0.393 ms (28 stages) +
  `attn_res attn_res_bank` 0.343 ms (24 stages) = 0.736 ms vs base `attn_res` 0.648 ms (52 stages).
  The 4-query kernel's extra shared arrays/registers and lower flexibility cost more than the
  duplicated source loads/rstd it removed.
- Reverted; not adopted.

## 2. wo_conv unroll_count(6) vs 12: neutral [M]
- Clean 2 runs (`METAL-perf2-engine-wo-unroll6`): 65.8 / 65.5 tok/s (15.19 / 15.27 ms) vs
  base 12 unroll 65.5 / 65.8 tok/s (15.24 / 15.19 ms) — no difference. Kept unroll 12.

## Conclusion
- Remaining attn_res/norm/bank stages are small and mostly latency/barrier bound; fusing across
  queries or collapsing threadgroups consistently loses core parallelism or adds register/shared
  pressure. Current verified best remains `caa8535` (~65.8 tok/s, trace-identical changes only).
