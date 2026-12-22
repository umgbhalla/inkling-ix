# checker: do two compiled kernels compute the same bits?

The Lean proofs cover models written by hand. This tool reads what the compiler made of the real kernels.

It runs a kernel's LLVM IR thread by thread. Addresses, sizes and loop counts are real numbers. Weights and activations are symbols.
Every output becomes a formula with each rounding in its place. Two kernels agree if the formulas are identical.
It also stops on a data race, a read of unset memory, a missing barrier, or a fast-math flag.

```sh
bash engine/build.sh
python3 checker/dense.py engine/build/dense.air                                # 3 minutes, --quick: 1 minute
python3 checker/attention.py engine/build/attention.air engine/build/stream.air # 7 minutes, --quick: 40 seconds
python3 checker/sabotage.py engine/build/dense.air                             # six broken kernels must be rejected
```

## Results, 2026-12-22 [M]

| Claim | Checked | Result |
|---|---|---|
| Each dense chunk kernel gives every token what `gemv` gives it | 7 kernels, 2,304 columns, first and last tile | the same |
| A chunk leaves the same attention outputs, K, V and conv caches as `attention_all` token by token | local and global, 4 or 5 tokens | the same |
| ... at the start of the text, with the plain and the compact grid | positions 0 to 4, KV heads 0 and 7 | the same |
| ... where the window starts to slide, and where the ring wraps | positions 1022 to 1025, 1278 to 1281, KV head 7 | the same |
| ... for keys beyond the distance table | positions 1022 to 1026, KV head 7 | the same |

These are checks at the listed sizes and positions, not proofs for all of them.

## What is trusted

- **Apple's last compiler stage**, from this IR to machine code. In particular, `llvm.fmuladd` lets it round `a * b + c` once or twice.
  The compiler emits that wherever the source says `s += a * b`: in attention, norms, convs, controllers and the output head, not in the dense and expert products.
  The checker assumes the same choice everywhere. Writing `fma()` in the source would remove the assumption.
- **The 8x8 matrix instruction**: a left-to-right fused chain, with the element layout measured in [probes/chunk-mm](../probes/chunk-mm/README.md).
- `exp`, `sqrt`, `dot`, `simd_sum` and the like give the same result for the same inputs. Nothing else is assumed about them.
- a + b = b + a and a · b = b · a, bit for bit. True unless both are NaN.
- The argument values in these scripts, copied by hand from `Engine.swift`, and the interpreter in `air.py` itself.

## Not covered yet

Experts, router, tile planner, norms, controllers, convs and the output head.
