# Lane-packed attention projections for verification

The single-token packed table has a different layout. This probe builds new lane fragments in memory from the official Instruct checkpoint, using the row eligibility code in probes/weights/row-window and the fragment layout from probes/weights/head-window. It changes the final projection store to BF16 rounding, as required by the attention projections.

Protocol numbers are [S]. Each command follows 48 visits and includes query, key, value, relative, gate, sink, dynamic taps where applicable and output projection. Small sink and tap matrices always use the engine kernels. Output projection uses independent synthetic attention output. This isolates the projections. It omits the attention calculation, output convolution, experts, drafting, head selection and host setup.

| Path | Weights and output |
|---|---|
| raw | Production gemm_step on row-major BF16 |
| mapped | BF16 fragments rearranged in lane order with row scatter |
| packed | Same permutation and scatter, 12-bit codes for complete eligible tiles and BF16 raw remainder |

Both candidates retain the 16 chains, ascending partial fold, final rounding and token mask. The host uses the engine stride of 431424 floats for capacity 1536. It initializes the entire input tile, including inactive rows. Projection outputs for every visit are retained separately. The host poisons all destinations, checks finite BF16 values and unchanged padding on the reference, and compares both entire result buffers byte for byte. The input projections and output projection are separated by a buffer barrier.

After 12 warmup commands, each width from 4 through 8 runs all 6 permutations. Times exclude packing, encoding and host comparisons. Reject below 0.25 ms raw minus packed in either order median or on any byte mismatch. The optional argument `reverse` reverses width and permutation traversal.

```sh
bash probes/megakernel/ix-astra/lanes/build.sh
probes/harness/ixprobe MK-astra-lanes --repeat 2 --timeout 90 --lease gpu,mem -- probes/megakernel/ix-astra/lanes/lanes
```

## Results

Both coordinator runs in `probes/results/clean/MK-astra-lanes` were clean. All 60 three-way comparisons matched [M]. The additional packed weights and row map used 1,032,413,184 bytes [M]. The six matrices across all visits total 2,576,351,232 raw bytes and 2,064,740,352 packed bytes including maps [M]. This is a layout count. The test did not sample memory traffic.

Median paired GPU savings in ms per projection sequence [M]. The two order columns indicate which path ran earlier in the permutation.

| Width | Raw first, run 1 | Packed first, run 1 | Raw first, run 2 | Packed first, run 2 |
|---|---|---|---|---|
| 4 | 1.522 | 1.038 | 1.794 | 1.033 |
| 5 | 1.376 | 1.278 | 1.406 | 1.179 |
| 6 | 1.479 | 1.177 | 1.463 | 1.117 |
| 7 | 1.640 | 1.253 | 1.726 | 1.276 |
| 8 | 1.403 | 1.132 | 1.529 | 1.163 |

Keep for engine tests at all measured widths. The layout change alone also helped. Against the mapped control the packed variant saved 0.729 to 0.992 ms [M]. These are isolated projection timings. They exclude the rest of the check and do not establish a live generation speedup.

## Forced checks with the drafter

`build-state.sh` takes the engine directory as an optional argument. By default it uses the sibling check-step worktree. It requires the matching built kernel library, Instruct tables and RedHat drafter. It compiles a private test host with a dispatch counter and read access to the drafter feature and KV buffers. The control uses symlinks to the same library and original tables, omitting only the optional lane table.

The test runs prepared checks with widths 1, 2, 5, 8, 9, 4, 6 and 7 [S]. It requires 288 lane dispatches per eligible check and none elsewhere [S]. It compares the target caches, history, scratch, token and generated IDs, then the drafter features, caches, hidden rows, guesses and confidence bits. Forced partial acceptance makes later checks overwrite prior speculative slots. This tests equality with matching schedules. Live adaptive generation can choose different widths as timings change.

```sh
bash probes/megakernel/ix-astra/lanes/build-state.sh
probes/harness/ixprobe MK-astra-draft-state --repeat 1 --timeout 60 --lease gpu,mem -- probes/megakernel/ix-astra/lanes/build/state
```

The coordinator's `MK-astra-draft-state/run-1.out` passed cleanly in 0.525 GPU seconds [M]. Across all 8 checks [M], the target and drafter comparisons passed. Dispatch counts were 288 at each width from 4 through 8, zero at widths 1, 2 and 9, and zero for the control throughout [M]. This isolates the lane table with the same query kernel on both sides.
