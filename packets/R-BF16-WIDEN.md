~~~text
id:         R-BF16-WIDEN
track:      T-REF
module:     ref/ixref/formats.py
status:     built
owner:      ix-astra
depends:    none
produces:   Lower the cost of loading official BF16 tensors into the CPU reference
ladder:     L4 [S] numerical reference. Preserve every stored word. No C-mode proof claimed.
acceptance: Exhaust all stored words and compare official values, timings, memory and engine loss.
branch:     pk/R-BF16-WIDEN
~~~

## Change

Allocate a zeroed pair of native unsigned halfwords for each result.
Store the source word in the high half and view the pair as a float.
The previous cast and shift produced a second full-width allocation.
The output is still a contiguous float array with the source shape.
The input stays read-only. No float arithmetic occurs during expansion.

## Checks

`python3 ref/tests/widen.py` reads all 65,536 possible words [M] from
a synthetic tensor file and checks both halves, including signed zero
and every NaN payload. On the official checkpoint, compare against
the previous cast and shift in blocks. All 463,159,296 output matrix
words and 7,077,888 layer-5 query words matched [M].

Mac16,6 with NumPy 2.3.3 [M]. Use the CPU and memory leases, a single
low-priority thread and the same mapped checkpoint. Alternate loader
order and drop each result before loading the next tensor. Exclude
samples with other high CPU use or an overlapping engine.

| Clean sweep | Repeats per implementation [M] | Original median ms [M] | New median ms [M] |
|---|---:|---:|---:|
| 10 dense matrices, 51,904,512 words [M] | 4 | 140.404 | 58.335 |
| 226 small matrices, 1,248,768 words [M] | 20 | 4.829 | 2.612 |

The dense sweep visits query, key, value, gate and output projections
in layers 0 and 17 [S]. The small sweep covers all text-model BF16
tensors with fewer than 50,000 words [S]. Both sweeps check all words.

Paired reads of the full output matrix used both orders in fresh
processes. When the new path ran first, original and new took
1,766.68 and 1,057.02 ms [M]. When the old path ran first, the times
were 2,064.11 and 738.81 ms [M]. File residency and allocation reuse
affect these times, so keep both orders.

A clean pair of full `engine/loss.py` processes over the saved
26-token t1 trace [M] reduced peak RSS from 4,736,450,560 to
2,883,796,992 bytes [M] and command wall time from 6.578 to 5.764 s [M].
Compare both log-probability arrays by shape, dtype and byte digest.
All 10,403,016 float64 entries [M] matched. Engine and reference losses
remained 1.1169 and 1.1144 nats [M] respectively. This comparison
measures the loader and scoring script, separate from GPU decode.
