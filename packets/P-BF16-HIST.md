~~~text
id:         P-BF16-HIST
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-astra
depends:    none
produces:   derive exponent counts from the joint histogram
ladder:     Integer histograms compared bin by bin [M]. No model execution.
acceptance: Preserve all integer bins and entropy reports. Compare paired histogram times.
branch:     pk/P-BF16-HIST
~~~

The original probe formed an exponent array and counted the entire
tensor again. The joint histogram contains every sign, exponent and
mantissa combination. Sum the sign and mantissa axes as integers before
calling the unchanged entropy function.

The first official layer 10 [S] query projection contained 7077888 [M]
words. On Mac16,6 [M], build 25F84 [M], NumPy 2.3.3 [M], single thread,
ixprobe CPU lease, load gate 4 [S], clean. Median histogram time across
8 [M] alternating pairs was 119.01 ms before and 40.70 ms after [M].
All bins matched in every pair. Tests also cover every BF16 pattern,
duplicates, a strided input and empty data. A synthetic checkpoint
matched the original stdout and unrounded totals.
