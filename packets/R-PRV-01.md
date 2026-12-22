```text
id:         R-PRV-01
level:      L4
module:     ix-apple-private
status:     closed
owner:      —
depends:    —
produces:   Read-only class/symbol inventories for ANE/Espresso/AGX/IOGPU/IOReport
acceptance: Inventory files under probes/results/private/; counts and notable symbols recorded; macOS build recorded
branch:     pk/R-PRV-01
```

## Findings

The raw dumps are no longer in the repository: nothing in the engine used them. The programs in `probes/prv` write them again.

- macOS 26.5.2 (25F84), M4 Max; private binaries are only in the dyld shared cache; `dyld_info` + dlopen/ObjC metadata dump used read-only [M].
- Written under `probes/results/private/`: `AppleNeuralEngine.txt` (34 ObjC classes, 133 exports), `ANECompiler.txt` (0 classes, 137 C exports), `Espresso.txt` (128 classes, 6574 exports incl. 292 `e5rt_*`; full list `Espresso.exports.txt`), `AGXGPURawCounter.txt` (5 C++ exports + probes), `GPURawCounter.txt` (6 classes, 30 exports), `IOGPU.txt` (47 classes, 375 exports), `IOReport.txt` (62 exports + channels), plus `GPUInfo`, `ANEServices`, `ANEClientSignals`, `MilAneflow` [M].
- No ObjC `_ANECompiler` class exists on this build; ANECompiler is C API (`_ANECCompile*`, layer descs/validators, `_ANECGetMutableWeight*`). AppleNeuralEngine has `_ANEClient`, `_ANEInMemoryModel`, `_ANEModel`, `_ANERequest`, IOSurface/event classes [M].
- Full method lists and key symbol summaries are in `probes/results/PRV-01.md` and the inventory files [M].
