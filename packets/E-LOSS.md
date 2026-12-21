~~~text
id:         E-LOSS
track:      T-MODEL
module:     engine/loss.py
status:     built
owner:      ix-astra
depends:    none
produces:   Score the trace without reading unused visit arrays into memory
ladder:     L4 [S] engine validation. Keep the original matrix product and reductions.
acceptance: Measure real and repeated fixtures, compare every log-probability and preserve reported metrics.
branch:     pk/E-LOSS
~~~

## Change

Map the fixed-length records read-only. Copy only the hidden states
needed by the matrix product. Center and normalize the new logit array
in place. Reuse the row maxima indices in each printed statistic, and
limit KL scratch arrays to one vocabulary row. Keep the same matrix
product, floating types, and axis order of each reduction.

## Checks

Run `python3 engine/tests/loss.py` for the synthetic file check. It
compares the raw float words with the previous expression, including
the final mean KL. For the end-to-end measurements use the official
head, the saved t1 trace, and the matching reference dump. Use the
same CPU loader before and after, with the CPU and memory leases and
no GPU activity. Record process peak RSS and time spent in the script
before hashing the two full log-probability matrices.

| Input | RSS before in bytes [M] | RSS after in bytes [M] | Before s [M] | After s [M] |
|---|---:|---:|---:|---:|
| Original t1, 26 records [M] | 2,883,796,992 | 2,813,198,336 | 5.472 | 5.014 |
| Repeated scoring fields, 156 records [M] | 3,811,524,608 | 2,894,495,744 | 21.145 | 20.686 |

One clean pair per fixture. Times are descriptive. Exclude samples
with other CPU load. Peak RSS fell 24.1% [M] on the larger fixture,
which repeats the same hidden states, token IDs and picks and zeros
unused visit fields. This fixture tests memory scaling only.

Both digests, shapes, dtypes, printed statistics and the raw KL scalar
matched. The original test covered 10,403,016 log probabilities [M] and
the repeated fixture covered 62,418,096 [M]. The original engine and
reference losses were 1.1169 and 1.1144 nats [M] respectively.
