~~~text
id:         E-PLAN-TILES
track:      T-MODEL
module:     engine/kernels/moe.metal plan_experts
status:     built
owner:      ix-astra
depends:    P-TILE-CHECK, E-THIN-EXPERTS
produces:   Reduce repeated router reads when forming expert tiles
ladder:     L4 [S] measured. Preserve the order and contents of every active tile and all indirect grids.
acceptance: Check tile ordering, class counts, padding and indirect grids over short and long chunks. Measure paired GPU time and compare full engine state.
branch:     pk/E-PLAN-TILES
~~~

## Expert tile planning

The old planner scanned all selected IDs twice for each of 128 experts
[S]. Read each ID once and store the selected slot in a shared array.
The router selects distinct experts per token, so each token and expert
pair has at most one slot. Its 4 bits [S] hold a presence flag and a slot
from 0 to 7 [S]. Atomic OR combines disjoint fields. The order of those
writes cannot affect the resulting word.

Count presence flags, compute a prefix within each SIMD group and add the
totals of the earlier groups. Enumerating each expert's nonempty fields
in token order preserves tile addresses, padding and the indirect grid.

## Checks

The CPU comparison now covers every chunk length from 2 to 256 [S] and
rotating slots at the boundaries of SIMD groups. Both libraries matched
272,792 routed items and the peak of 184 wide records [M]. Independent
engines matched after each step, including a 1,510-token prompt [M].
Separate runs matched 244,589,572 state bytes and 1,612,800 neural hidden
bytes [M]. Chat and code with neural drafting and the short reference
with copy drafting matched all 384 original plain continuation IDs [M].

## Measurements

Compare against 2d8aa81 [S] using the same host, head table and other
shaders. Each number below is the median paired GPU saving over matching
positions in the whole engine. The second run reverses library order.

| Verification tokens [S] | Pairs per order [M] | Original first, ms [M] | Changed first, ms [M] |
|---:|---:|---:|---:|
| 2 | 30 | 0.171 | 0.508 |
| 8 | 6 | 0.871 | 0.717 |
| 16 | 8 | 1.011 | 0.944 |
| 29 | 3 | 1.741 | 2.307 |

For prompt widths 32, 64 and 256 [S], the original-first runs saved
2.428, 2.072 and 17.222 ms GPU [M]. The widest run had only 3 timed
pairs and the wall change was +365.486 ms [M]. As with the dense tests,
the long alternating waits make this unsuitable for a throughput claim.
Raw timings are under `probes/results/clean/ixperf-pcheck-plan-*`.

Isolating the planner over 48 visits at width 256 [S] reduced median
GPU time from 16.617 to 1.281 ms [M] over 18 samples each [M]. The
replay uses a 26-token routing trace [M] and shifts the expert IDs
between repetitions. It compares complete output buffers including
unused records. See `ixperf-plan-mark-*`.
