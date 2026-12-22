~~~text
id:         P-ENCODE-CPU
track:      T-HW
module:     probes/chunk-mm/encode.swift
status:     built
owner:      ix-astra
depends:    P-PROMPT-STEPS
produces:   Isolate per-thread CPU cost for encoding a verification or prompt step
ladder:     L4 [S] measured. Reuse the production engine solely to encode work.
acceptance: Do not submit any commands. Alternate library order at paired positions. Measure thread CPU time apart from elapsed time and reject invalid dimensions.
branch:     pk/P-ENCODE-CPU
~~~

## Reproduction

Compile `probes/chunk-mm/encode.swift` with the production Swift sources
listed in its header. Use the same host for both libraries. Run through
`ixprobe` with CPU, GPU and memory leases. The probe allocates the engines
and encodes real commands without submitting them.

~~~text
encode MODEL IDS FIRST.metallib SECOND.metallib PAIRS WIDTH ...
~~~

Each width needs a full chunk of input. Widths up to the draft limit
(29 [S]) encode verification with every output head. Wider chunks encode
prompt processing without the final pick. The engines use identical
positions, opposite orders on alternate pairs, and the maximum requested
chunk allocation. Both must use the same head setting.

Each sample times just `Engine.step`. The thread clock excludes waits
while the encoding thread is off CPU. Elapsed time also includes those
waits and the clock reads. After 2 warmup pairs [S] the probe reports
the medians and the median of the same-position differences, second
minus first. Negative changes mean lower cost.

No model state advances. Use `steps.swift` to compare results and actual
GPU times. Check CLI throughput independently.

## Checks

Bad counts, missing arguments, invalid IDs, out-of-range widths and inputs
shorter than the widest requested chunk failed before engine construction.
The same-library check used one timed pair with widths 1, 29, 30 and
256 [S]. It reported 1, 29, 0 and 0 output heads respectively [M].
The no-submission check held in every case. The engine comparisons
also ran in both library orders with 10 timed pairs per width [M].
