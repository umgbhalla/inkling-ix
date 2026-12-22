# checker: do two compiled kernels compute the same bits?

The Lean proofs cover models written by hand. This tool reads what the compiler made of the real kernels.

It runs a kernel's LLVM IR thread by thread. Addresses, sizes and loop counts are real numbers. Weights and activations are symbols.
Every output becomes a formula with each rounding in its place. Two kernels agree if the formulas are identical.
It also stops on a data race, a read of unset memory, a missing barrier, or a fast-math flag.

```sh
bash engine/build.sh
python3 checker/dense.py engine/build/dense.air                                # 3 minutes, --quick: 1 minute
python3 checker/attention.py engine/build/attention.air engine/build/stream.air # 13 minutes on a slow core, --quick: 95 seconds. Add part of a case name to run only that
python3 checker/blocks.py engine/build                                         # 7 minutes. Add -experts to skip those: 1 minute
python3 checker/packed.py engine/build/dense.air engine/build/attention.air engine/build/whole.air  # 10 seconds. Two broken packings must be caught
python3 checker/sabotage.py engine/build                                       # nine broken kernels and eleven uses of unset memory must be rejected
```

## Results, 2026-12-22 [M]

The `attention_chunk` rows below are from before it added up in blocks. `attention.py` cannot read the new kernel yet: it stops at `llvm.memset` and `switch`.
The gate still compares whole runs byte by byte.

| Claim | Checked | Result |
|---|---|---|
| Each dense chunk kernel gives every token what `gemv` gives it | 7 kernels, 2,304 columns, first and last tile | the same |
| A chunk leaves the same attention outputs, K, V and conv caches as `attention_all` token by token | local and global, 4 or 5 tokens | the same |
| ... at the start of the text, with the plain and the compact grid | positions 0 to 4, KV heads 0 and 7 | the same |
| ... where the window starts to slide, and where the ring wraps | positions 1022 to 1025, 1278 to 1281, KV head 7 | the same |
| ... for keys beyond the distance table | positions 1022 to 1026, KV head 7 | the same |
| Expert tiles of 2, 4, 8 and 16 users give each user what the one-token expert kernel gives | 4-bit and 8-bit, 2,304 and 1,152 columns, full tiles and tiles with one place empty | the same |
| Attention output with its conv, and the block end with its conv | 4 or 5 tokens from positions 0, 5 and 30, where the history ring wraps | the same |
| 12-bit packed `gemv` and `wo_conv` ([whole.metal](../engine/kernels/whole.metal), sha1 a97aebd1) | first and last packed pair, first and last raw pair, at 1,866 packed rows of 2,304; conv position 5 | the same |
| Norms, controller norms, expert activation | 2 tokens | the same |
| Activation rounding (4-bit and 8-bit) and the router | 2 tokens, 8 random choices of the branches that depend on data | the same |

On a shared machine, run these through `probes/harness/ixprobe ID --repeat 1 --timeout 600 --lease cpu -- ...`.

These are checks at the listed sizes and positions, not proofs for all of them.

## What is trusted

- **Apple's last compiler stage**, from this IR to machine code. A plain `a * b + c` would let it round once or twice (`llvm.fmuladd`).
  So the kernels checked here write `fma()`, and none of that is left in them. The output head and the drafter still have some:
  the head's error bound covers both choices, and the drafter cannot change the text.
- **The 8x8 matrix instruction**: a left-to-right fused chain, with the element layout measured in [probes/chunk-mm](../probes/chunk-mm/README.md).
- `exp`, `sqrt`, `dot`, `simd_sum` and the like give the same result for the same inputs. Nothing else is assumed about them.
- a + b = b + a and a · b = b · a, bit for bit. True unless both are NaN.
- The argument values in these scripts, copied by hand from `Engine.swift`, and the interpreter in `air.py` itself.

## Not covered yet

- **The tile planner** (`plan_experts`). It uses atomics. The expert checks take its tiles as given.
- **The output head.**
- **The planner for large prompt chunks** (`plan_rowpair` in [plan.metal](../engine/kernels/plan.metal)). Its 32-row expert kernels ([rowpair.metal](../engine/kernels/rowpair.metal)) gave the same formulas in 8 of 8 cases [M], but the commands above do not run them yet.
- **Global attention of one token past 4,096 positions** (`attention_blocks` and `attention_join` in [attention_far.metal](../engine/kernels/attention_far.metal)).
- Block mixing (`attn_res`), `attn_res_norm`, `controller_up` and `embed`: one kernel serves both paths, called once per token, so there is no pair to compare.
- That `Engine.swift` calls the kernels in this order with these buffers. The GPU state test in `scripts/gate.sh` covers that.
