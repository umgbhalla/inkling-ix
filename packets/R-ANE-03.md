```text
id:         R-ANE-03
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    —
produces:   ANE op/dtype hints from ANECompiler exports and Core ML routing observations
acceptance: Op × dtype support matrix with source per cell; fallback check via compute plan/compiler output
branch:     pk/R-ANE-03
```

## Findings
- ANECompiler exports validators/descriptors for Conv, MatrixMult, Linear, Softmax, LayerNorm, InstanceNorm, L2Norm, LRN, MinMaxNorm, Reduction, Gather, TopK, Sort, NMS, SDPA, ElementWise/ScaledElementWise, Neuron, Pool, Pad, Reshape, Transpose, Flatten, Tile, Concat, Resize/CropResize, SpaceToBatch/Channel, PixelShuffle/Unshuffle, GOC/DynamicGOC, DynamicSlice, RingBufferWriter, Random, Dropout, AffineTransform, ArgMinMax, Broadcast, CrossProduct, GlobalArgMinMax, InputView, Shape, ResizeAs [S inventory].
- No explicit RMSNorm/tanh/sigmoid descriptor names; may map to Norm/Neuron/ElementWise; requires compile/plan tests [E].
- Core ML compute plan on this build routes fp16 matmul to ANE at M≥128 and CPU at M≤64/M=1 (K=2304,N=1152) [M].
- Full op × dtype support matrix (gather, softmax, RMSNorm, tanh, sigmoid, conv1d, top-k; fp16/int8/fp32) not yet tested.
- Details: `probes/results/ANE.md`, `probes/results/private/ANECompiler.txt`, `AppleNeuralEngine.txt`.
