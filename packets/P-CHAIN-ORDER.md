~~~text
id:         P-CHAIN-ORDER
track:      T-HW
module:     probes/chunk-mm
status:     built
owner:      ix-astra
depends:    E-HEAD-ORDER
produces:   Compare the production dot kernels against independent ordered CPU sums
ladder:     L4 [S] measured GPU agreement. No change to engine arithmetic.
acceptance: Check dense, expert and screened head paths, include an order-sensitive token choice, fail on a bit difference and refuse incompatible libraries.
branch:     pk/P-CHAIN-ORDER
~~~

## Results

Run the production Metal library through `probes/chunk-mm/verify.swift`.
The plain CPU loop keeps one accumulator through each chain, uses Float.addProduct
and rounds the final sum to BF16 where required. Random inputs use the full
float fraction. Fixed examples distinguish a split product, reordered partial
sums, lost carries, a tree reduction and ties at the BF16 rounding point.

| Kernel family | Cases [S] |
|---|---|
| Dense | Widths 2304, 3072, 4608. Both tile sizes, rounded and raw. |
| Experts | NVFP4 blocks of 8 and MXFP8 blocks of 16. Both input widths, tiles of 7, 15 and 16 users. |
| Head | Full, reversed survivors, odd count, ties, overflow, forced fallback, tiny and nonfinite inputs. |

The library at a2e7b11 [S] failed on 13 results or guard words [M],
including the close decision in both screened paths. The repaired engine
passed 9139 result words and 3857417 guard words [M] in a clean run.
A pre-change library from 01f3e82 [S] exited before dispatch [M].
These are finite test cases on this device. They do not establish an
instruction order on other devices.
