# Which Metal dispatches should share work?

On Hyperion, keep independent rows together and preserve the boundaries
that publish shared data. The first useful comparison is a group per live
job, followed by replaying a fixed set of dispatches. A persistent kernel
for an entire model needs a progress argument as well as faster arithmetic.

## What the other implementations actually run

| Source | Evidence [S] | What to try here |
|---|---|---|
| [metal-megakernel, Inkling](https://github.com/saurabhghatnekar/metal-megakernel/blob/f4c3899b726236ba0c17818a8d9249b74b509f06/README.md#L72-L90) | On M2 Max, the Metal 4 [S] unified encoder took 21.78 ms [S] for one row against 25.21 ms [S] for the hybrid. At 8 rows [S] it took 93.06 ms [S] against 287.1 ms [S] for persistence. On a 29.6 MB [S] DSpark workload the result reversed, 1.056 vs 0.947 ms [S]. | Distinguish cache-resident work from streaming the target. The API generation here is independent of the chip name. |
| [Megakernel Zoo, Mac](https://github.com/dangxingyu/megakernel-zoo/blob/95e315c808a7d935c10ef924a8fc0d901bfc3b89/mac/README.md#L93-L136) | M5 Max, one greedy HTTP stream, 64 prompt and 1,024 generated tokens [S]. Its synthetic and natural results were 123 and 194 tok/s [S], using DSpark and copies. | [The run log](https://github.com/dangxingyu/megakernel-zoo/blob/95e315c808a7d935c10ef924a8fc0d901bfc3b89/runs-mac/fable-c-m5max-2/progress.md#L27-L37) suggests an exponent window per dense row, raw fallback for outliers and grouping work by expert. Benchmark those independently. Base has no bundled DSpark weights. |
| [FlashRT on Inkling](https://github.com/flashrt-project/FlashRT/blob/main/docs/inkling2_apple_usage.md) | Resident single-sequence decode, indirect command buffers for multi-row execution, additional storage for rearranged expert weights. | Compare like shapes with the same memory budget. Include repacking, residency and first-use costs separately. |
| [Lithos design](https://github.com/lithos-ai/lithos-metal/blob/main/docs/design/apple-gpu.md#synchronization-and-dispatch-boundaries) and [Metal runtime](https://github.com/lithos-ai/lithos-metal/blob/6653b7df5f2c4392ec7b038960f2796b1499923f/runtime/src/metal_core.mm#L233) | A recorded sequence can keep dispatch boundaries and explicit barriers. | Replay a fixed shape, update data by buffer, keep indirect expert counts dynamic. Compare the same kernels and the same synchronization first. |
| [Strata's residual experiment](https://github.com/Niko1221/Strata/issues/7528) and [MLX attention selection](https://github.com/ml-explore/mlx/blob/ea48aa88718d5fa25d011d75bd65fb28dc14f703/mlx/backend/metal/scaled_dot_product_attention.cpp#L720-L840) | Work ownership and group limits depend on the shape. | Change token ownership before touching a reduction tree. Preserve query, cache and history ownership across chunk boundaries. |

Zoo's [correctness checks](https://github.com/dangxingyu/megakernel-zoo/blob/95e315c808a7d935c10ef924a8fc0d901bfc3b89/mac/README.md#L215-L230)
compare the request path with its own serial engine and use tolerances for
the CPU reference. Neither comparison transfers to the Base engine. The
[Apple Silicon study](https://arxiv.org/abs/2610.31479) even saw speculation
slow its tested single-request workloads. Use committed tokens per wall
second on the actual prompts, including proposal, verification and recovery.

## Our own tests

On 2026-12-28 we tested six ideas on the Instruct engine. One is in the engine: the gate projection beside attention.
Results and the two open tests: [probes/megakernel](../../probes/megakernel/README.md).

## What we measured on Hyperion

On M4 Max, macOS build 25F84 [M], we reran the
[dispatch probe](../../probes/metal-undoc/barrier_cost.swift) and the
[writer/reader probe](../../probes/metal-undoc/fence_order.swift). The
timing case uses a concurrent encoder and an almost empty kernel. The
ordering case reuses the same buffer across consecutive writes and sums.

| Between dispatches | GPU us per empty dispatch, clean runs [M] | Wrong sums per run [M] |
|---|---:|---:|
| Nothing | 0.399 / 0.382 [M] | 1,999 of 2,000 in both [M] |
| Buffer memory barrier | 3.797 / 4.000 [M] | 0 of 2,000 in both [M] |
| Resource memory barrier | 3.851 / 3.755 [M] | Untested in the ordering probe |
| Update and wait on the same encoder's fence | 0.393 / 0.346 [M] | 1,999 of 2,000 in both [M] |

The fast fence result cannot justify replacing a required barrier. These
are tests of this encoder pattern only. A third run had 67.8% [M]
competing CPU activity and is excluded. Reproduce from the repository
root with the same scratch-only completion checks and poisoned outputs.
All command parameters below are [S].

~~~bash
(
set -eu
IX_TMP=$(mktemp -d)
export IX_TMP
trap 'rm -rf "$IX_TMP"' EXIT
for name in barrier_cost fence_order; do
    sed -e '/cb.commit(); cb.waitUntilCompleted()/a\
  precondition(cb.status == .completed)
' -e '/func run(_ mode: Int) -> Int {/a\
  memset(out.contents(), 0xff, out.length)
' "probes/metal-undoc/$name.swift" >"$IX_TMP/$name.swift"
    taskpolicy -b nice -n 19 swiftc -O -j 2 "$IX_TMP/$name.swift" -o "$IX_TMP/$name"
done
tag="barrier-check-$$"
probes/harness/ixprobe "$tag" --lease gpu --repeat 3 --timeout 15 --max-wait 75 -- \
    bash -ec '"$IX_TMP/barrier_cost"; "$IX_TMP/fence_order"'
cat probes/results/clean/"$tag"/run-*.{meta,out}
)
~~~

Two internal controls change the decision. Removing 96 [M] barriers in
[attention](../../probes/results/ENGINE-ATTENTION-BARRIER.md) saved only
about 0.05 ms/token [M] in one comparison and the repeat overlapped
baseline. Multiplying the empty-kernel cost by the barrier count would
overstate this saving. [Fusing SwiGLU and quantization](../../probes/results/ENGINE-LONGCTX-SWIGLU.md)
preserved the tested IDs but dropped from 63.4 to 59.7 tok/s [M]. Reducing
the number of independent groups can cost more than a launch.

## Where to cut this engine

The [engine](../../engine/Engine.swift) already co-encodes work.
For a prompt attention visit, the concurrent encoder orders the work as follows.

~~~text
dense projections -> query preparation --+          +-> attention -----+
                  -> key/value stores ---+-> barrier+-> save history* -+-> barrier -> output projection
* The key/value stores read the old convolution ring before it is updated.
~~~

[Compact prompt attention](../../packets/E-LONG-GRID.md) removes idle
groups inside this region. It changes no producer/consumer edge. The
[expert planner](../../packets/E-PLAN-TILES.md) and
[narrow expert tiles](../../packets/E-THIN-EXPERTS.md) already group
repeated experts. A useful new control is to measure distinct experts,
loaded tiles and padding per visit under the same routes. A tile can be
reread. Unique expert count alone cannot tell us DRAM traffic.

- **First isolate scheduling.** Compare one dispatch per token with one
  group per token for residual mixing. Bind the first active token, offset
  residual input and output only, and keep the original reduction and
  gain. Compare all state bytes, then CPU encoding with no submission,
  then GPU and wall time with reversed library order. Keep the old path
  when the gain disappears at the wall.
- **Then isolate submission.** Record the fixed part of a visit as an
  indirect command buffer. Keep every dependency and pipeline identical.
  Charge updates, residency declarations and barriers. A smaller encoding
  interval only helps latency if it shortens the observed critical path.
- **Only then change the cut.** Test producer/consumer fusion where one
  group can own all inputs and outputs. Keep a dispatch boundary if the
  next operation needs data from groups that may be unscheduled. Reject
  mismatched state, command errors, timeouts and slower wall time.

## Why a spin barrier is a separate problem

The [Metal language specification](https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf)
limits threadgroup barriers to the group. Apple's
[stage synchronization guide](https://developer.apple.com/documentation/metal/synchronizing-stages-within-a-pass)
covers dependencies within a pass. A device atomic may publish a value,
but publication cannot make an unstarted producer run.
[Workgroup progress experiments](https://arxiv.org/abs/2109.06132)
observed different behavior across GPUs, including earlier Apple devices.
[An occupancy calibration](https://github.com/saurabhghatnekar/metal-megakernel/blob/f4c3899b726236ba0c17818a8d9249b74b509f06/src/main.rs#L146-L190)
samples a particular device and kernel. Recompilation or register pressure
can change residency. We have no portable grid-progress proof for this chip.

[MPK](https://arxiv.org/abs/2512.22219) and its
[scheduler](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/python/mirage/mpk/persistent_kernel.py#L264-L292)
make task dependencies explicit. [MonoMoE](https://arxiv.org/abs/2609.04244)
moves parallelism to weight tiles for sparse decode.
[Weave](https://arxiv.org/abs/2611.27765) addresses route-dependent work
across devices. Those papers motivate cost models and controls here.
[Where to cut](https://arxiv.org/abs/2610.35336) and
[why residency can mislead](https://arxiv.org/abs/2611.00495) suggest
checking a conventional schedule alongside bounded regions and measuring
useful overlap. Being resident at the same time is insufficient evidence
that either group made progress.
