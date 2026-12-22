~~~text
id:         P-HEAD-MASK
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-perf
depends:    none
produces:   reuse the output-head candidate mask
ladder:     L4 [S] proxy screen only. No model execution.
acceptance: Identical counts and winners on edge cases and paired proxy runs. Lower screening time.
branch:     pk/P-HEAD-MASK
~~~

For refmath O2 [S], count and test the same inclusive mask. With all
24 [S] winners kept, this removes 24 [S] redundant full comparisons per screen.

On Mac16,6 [M], build 25F84 [M], NumPy 2.3.3 [M], single thread,
ixprobe CPU lease, load gate 5 [S], clean. Median of 6 [M] alternating pairs
on synthetic float32 [S] scores of shape 24 by 200058 [S] with seed 0 [S],
including argmax but excluding matrix products, fell from 108.05 ms [M]
to 17.10 ms [M]. Counts and winner flags matched in every pair.
The first 2057 [M] official rows also gave identical stdout for the full proxy
sweep. Run `python3.12 -m unittest discover -s probes/weights` [S] for
tie, missed-winner and randomized coverage. No inference speed claim.
