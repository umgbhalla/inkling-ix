~~~text
id:         E-CLI
track:      T-MODEL
module:     engine/main.swift
status:     built
owner:      ix-astra
depends:    none
produces:   Finite single-token timing and early rejection of invalid CLI input
ladder:     L4 [S] engine. Preserve valid model outputs and arithmetic.
acceptance: Test single and multi-token commands, invalid modes, counts and IDs. Check trace and feature output.
branch:     pk/E-CLI
~~~

## Validation

The first generated token comes from the prompt. The old CLI divided
by zero when printing rates for that case. Use monotonic elapsed time
and omit the rates for an empty decode. Count the extra profiling step
when validating the sequence length against the Base configuration
limit of 524,288 positions [S]. Reject padded vocabulary rows, malformed
IDs, unknown commands and nonpositive counts before engine creation.

Run `python3 engine/tests/cli.py engine/build/ix` for the no-model tests.
All 17 invalid cases [M] returned status 2 [M] with a diagnostic on
stderr and no IDs on stdout. Supply the checkpoint as the last argument
under ixprobe with the GPU lease to include the generation checks.
On a 64-token prompt [M], single generation, profiling and the prefix
of the 3-token output [M] agreed and timing stayed finite.

Against E-LOCAL-KV on t1, all 128 greedy IDs [M] matched. The trace of
70,606,952 bytes [M] and feature file of 958,464 bytes [M] each matched
byte for byte. The clean generation run decoded at 65.5 tokens/s [M].
