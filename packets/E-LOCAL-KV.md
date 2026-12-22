~~~text
id:         E-LOCAL-KV
track:      T-MODEL
module:     engine
status:     built
owner:      ix-astra
depends:    none
produces:   Bounded local KV rings with full global history in the serial engine
ladder:     L4 [S] engine. Preserve all arithmetic and time order. No C-mode proof claimed.
acceptance: Check allocation sizes, disjoint visits, wraparound, tracing and paired decode against full storage.
branch:     pk/E-LOCAL-KV
~~~

## Addressing

Use the same prelude, repeated core and coda ranges for cache allocation
and step execution. Each visit owns a disjoint span in each buffer.
Global visits keep every position. Local visits keep the smaller of
the capacity and 1,024 rows [S]. A write at position p replaces only
p minus 1,024 [S], which is outside the current window. Mask cache
addresses only. Absolute positions still determine the first key,
relative bias, convolution state, and accumulation order. The current
row is shared within the threadgroup as before.

This applies to the serial engine of that time. The engine now keeps up to 1,280 rows [S] per local visit, the window plus one prompt chunk. A batched prefill that writes several
new positions before computing earlier queries must keep any older keys
those queries still need.

## Memory and correctness

Against d0b3bd6 with E-LOAD [S], an instrumented run with capacity
8,192 [S] recorded combined Metal key and value buffer lengths of
1,610,612,736 bytes before and 436,207,616 bytes after [M], down
72.9% [M]. Only the KV buffers are included. The host layout test checked all 48 visits [M] for capacities from 1 to
524,288 [S] without allocating the large buffers.

The unmodified CLI produced the same 8 greedy IDs [M] after 1,028
prompt tokens [M] from repeated t1. In a separate trace build with
the larger capacity, process the prefix without the output head and
record the last 7 positions [M], from 1,021 through 1,027 [M].
The two traces matched across 19,009,564 bytes [M], including every
key and value row, attention output and final pick. The full t1 trace
of 70,606,952 bytes [M] also matched the saved GPU baseline.
`engine/check.py` reports the existing final hidden-state error
of 0.8091 [M] against the CPU vector. No proof of C-mode parity.

The standalone Metal test used the same logical keys and values in
each rotation. It checked all scores and output words through position
4,096 [M] and the independent global write at position 2,048 [M].
As a control the old full-storage shader failed the ring test at
the first wrapped write, position 1,024 [M]. The updated shader passed.

## Short decode

Fresh processes on the same warm checkpoint and verified head table.
All 128 greedy IDs [M] matched on each run. The table includes every
clean pair. One additional pair flagged for other CPU use is excluded.
The first baseline had an unexplained stall, so use the paired median.

| First run | Full storage tokens/s [M] | Local rings tokens/s [M] |
|---|---:|---:|
| Full | 32.7 | 63.1 |
| Rings | 63.0 | 62.9 |
| Full | 65.8 | 65.9 |

Median throughput was 63.0 and 63.1 tokens/s [M] respectively. The
benefit is the smaller allocation. No decode speedup is claimed.
