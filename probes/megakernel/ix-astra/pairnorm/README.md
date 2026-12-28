# Later-pass MLP residual and controller normalization

The message is ready after the cross-pass mixes. The experiment moves its normalization beside the existing attention controller work. The stream normalization then happens at the end of the MLP residual dispatch. The fused kernel must also write the full precision residual `u` for controller_up. The early message writes only the second half of the MLP pair. Sizes and positions here are from Engine.swift and the probe [S].

```
A   attention pair norms                 | attn_res | pair_norm |
B   attention pair norms + message norm  | residual with stream norm |
```

The probe measures the affected stages only. It omits the heavy work between the attention and MLP controllers. Each command covers 96 synthetic sites and preserves the original pair offsets. Query, message and residual values include zero, constant, cancellation, small values, tied query scores, BF16 inputs, and a dominant source. The previous pass's messages are inputs. The probe does not simulate a complete draft rollback or run the downstream controller.

| Core layer [S] | Source slots [S] | Additional term [S] |
|---|---|---|
| 6 | 0, 1, 7 | none |
| 7-11 | 0, 1, first | add slot 7 to first |
| 12 | 0, 1, first, 7 | none |
| 13-17 | 0, 1, first, first+1 | add slot 7 to first+1 |

Here first is 5 then 2 [S]. Engine.swift appends the previous partial after a boundary. A slot that was partial stays in the source list for the rest of that pass. The attention controller uses pair slots 0, 2 and 3 [S]. The MLP uses slot 1 [S]. The harness checks every pair slot and the full precision stream after each full comparison. Distinct poison fills expose unwritten outputs.

## Rounding and acceptance

The installed stream.air shows scalar fmul followed by vector fadd in pair_norm [M]. The last compiler stage can still change contraction. The build keeps the original reference flags and produces two candidate kernels with implicit contraction disabled. One uses a separate multiply and add, the other explicit fma. The probe constructs rounding-sensitive vectors, compares both GPU candidates with both halves of original pair_norm, and stops if the GPU cannot distinguish the candidates or neither matches. The fused variant then has to match the entire original output.

After 16 warmup slices, measure 24 pairs per comparison [S]. Alternate the order and reverse visit traversal. Require at least 1.5 us saved per site in each order and at most 0.3 us extra per early stage [S]. Any byte mismatch rejects the change.

```sh
bash probes/megakernel/ix-astra/pairnorm/build.sh
probes/harness/ixprobe MK-astra-pairnorm --repeat 2 --timeout 60 --lease gpu -- probes/megakernel/ix-astra/pairnorm/norm
```
