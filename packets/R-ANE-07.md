```text
id:         R-ANE-07
level:      L4
module:     ix-apple-private
status:     partial
owner:      —
depends:    R-PRV-01
produces:   Private ANE/Espresso capability comparison table from read-only inventory
acceptance: Capability comparison table with source per row; private calls only behind private-apple after review
branch:     pk/R-ANE-07
```

## Findings
- Inventory-backed capability table in `probes/results/ANE.md` compares public Core ML vs private AppleNeuralEngine/ANECompiler/Espresso e5rt [S].
- Private surface adds: direct `_ANECCompile`/`_ANECCompileOnline`/`_ANECCompileOffline`/`_ANECCompileJIT` + layer descriptors; `_ANEClient` load/evaluate; `_ANEInMemoryModelDescriptor`/`_ANEInMemoryModel`; IOSurface/Metal-buffer aliasing (`_ANEIOSurfaceObject`, `mapIOSurfaces*`, `e5rt_buffer_object_create_from_iosurface/_mtlbuffer`); shared events/chaining; mutable weights (`_ANECGetMutableWeight*`, `_ANECValidateMutableProcedureInfo`); real-time task/QoS; perf stats/analytics; custom compiler options [S].
- Espresso exports 292 `e5rt_*` symbols across compiler/execution stream/tensor/buffer/event/program APIs [M].
- Only read-only `_ANEDeviceInfo` was called; no private compile/evaluate/weight-update behavior tested. Private track stays behind feature `private-apple` per spec/08.
- Details: `probes/results/ANE.md`, `probes/results/PRV-01.md`, inventory files under `probes/results/private/`.
