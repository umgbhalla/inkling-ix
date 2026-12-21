# Building clean probes

    swiftc -O -framework Metal -framework Foundation probes/clean/bf16_denorm.swift -o probes/.bin/bf16_denorm
    clang -O1 -mcpu=apple-m4 -ffp-contract=off probes/clean/sme_exact.c -o probes/.bin/sme_exact -lm

Note: do NOT use -march=armv9-a+sme2. armv9-a implies SVE2, the compiler then auto-vectorises ordinary code with
SVE instructions, and M4 has no non-streaming SVE, so the program dies with SIGILL [M]. Use -mcpu=apple-m4.
Use -ffp-contract=off so scalar reference code is not silently fused into FMA.

Run every probe through probes/harness/ixprobe.
