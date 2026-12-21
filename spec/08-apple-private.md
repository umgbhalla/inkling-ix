# 08. Private Apple API research track

Goal: find inference capability Apple does not expose publicly, on this machine only.
Everything here lives in `ix-apple-private`, behind feature `private-apple`, and is never part of exact mode
unless a path is proven bit-identical to C-mode.

## Ground rules
- Own machine, own research, no redistribution of Apple binaries or headers.
- Do not disable SIP or install kernel extensions without explicit user approval.
- Every experiment records macOS build; private APIs can break on any update.
- Read-only discovery first (class-dump of Objective-C metadata, symbol lists, documentation of what exists); calling comes second.

## Present on this Mac [M]
PrivateFrameworks: AppleNeuralEngine, ANECompiler, ANEServices, ANEClientSignals, Espresso, MilAneflow, AGXCompilerCore, AGXGPURawCounter, IOGPU, MetalTools, GPUToolsCapture/Replay/Diagnostics.
CPU: SME + SME2 (public ARM ISA, not private, but under-used).

## Targets

| Id | Target | What it could give | Known prior work | Risk |
|---|---|---|---|---|
| PV-ANE | Neural Engine via _ANEClient / _ANECompiler / Espresso e5rt | extra matmul engine for dense sub-blocks (projections, norms, attention with explicit masks) during prefill, or a separate dense draft model; power efficiency. MoE routing (sigmoid gate, top-8, dynamic expert gather), int32 indexing and dynamic-index gather have no ANE path; M4 ANE weight-read ~67 GB/s (M4 Max unknown) makes ANE decode of ~2 GB active weights/token far slower than GPU [E] [S https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ §5.2, §7.5, §14.3] | maderix/ANE, Orion (arXiv 2603.06728), mweinbach/ane (a copied snapshot of maderix/ANE, not independent [S https://github.com/mweinbach/ane README]), ANEForge (arXiv 2606.17090), ane-infer; ANE architecture paper (arXiv 2606.22283) | not C-mode exact: fp16 I/O and multiplies, but a wide accumulator (Q15.16 fixed point on M4 per 751K, "fp32-class" per Bryngelson on M1) that overflows to inf at 32768; breaks on updates. The "5–9%" figure is training-loop utilisation in the maderix README (no wiki exists); peak deep-graph utilisation is ~94-100% (18.6-19 TFLOPS fp16) [S https://github.com/maderix/ANE README; https://751k.github.io/Apple-Neural-Engine-Microarchitecture-Study-M6/en/ ch8; https://arxiv.org/abs/2606.22283 §3.2] |
| PV-IOREPORT | IOReport energy + bandwidth channels | joules/token, DRAM power, GPU power without sudo | macmon, mactop, macpow, actop | On macOS 26.5.2 all Energy Model channels (GPU, ANE, DRAM, DCS, AMCC, CPU) update without sudo [M /private/tmp/claude-501/s/418748911588/scratchpad/prv/ioreport_sample_500ms.tsv]. macOS 27 gates PMGR Energy Model behind com.apple.private.pmgr.nrg.reporting (root does not help; only AGX "GPU Energy" stays live) [S https://github.com/k06a/macpow/blob/HEAD/README.md L204-218; https://github.com/vladkens/macmon/blob/HEAD/readme.md L242-248]. Byte-exact AMC Stats DRAM counters are not subscribable unprivileged; only PMP DCS BW AMCC histograms (32 GB/s bins) work [M]. IOReport is /usr/lib/libIOReport.dylib, not a framework [M] |
| PV-COUNTERS | AGXGPURawCounter / Metal counter sets | per-kernel occupancy, cache hit rates, stall reasons | Instruments; Asahi AGX docs | Public MTLCounterSet on M4 Max is timestamp-only, stage-boundary sampling only [M]. Private GPURawCounter fails to instantiate AGXGPURawCounterSourceGroup unentitled [M]. Catalogue AGXMetalPerfCountersExternal.plist: 3905 counters with SHA-256-hashed names in 41 partitions [M]. Per-kernel occupancy/stall/cache counters are not obtainable in-process; Instruments is the external oracle [M /private/tmp/claude-501/s/418748911588/scratchpad/prv/probe_out.txt, grc_out.txt] |
| PV-AGX-ISA | AGX compiled shader inspection (applegpu disassembler, AGXCompilerCore) | see what the Metal compiler emits; tune MSL to it | dougallj/applegpu (G13); Asahi Mesa | M4 (G16) ISA largely undocumented |
| PV-IOGPU | IOGPU wired limit, residency, page behaviour | larger GPU-wired working set, fewer faults | iogpu.wired_limit_mb sysctl (public-ish, needs sudo) | system stability; user approval needed |
| PV-SME | SME2 outer products on P cores | CPU co-execution: drafter, sampler, prefill share | llama.cpp KleidiAI, SMEPilot (arXiv) | public ISA; numerics must follow cspec |

## Experiment card (packets/PV-*.md)

~~~text
id, hypothesis, API surface touched, read-only or calling, macOS build,
result numbers [M], numerics vs C-mode (bit-exact? KL?), stability across reboot,
decision: adopt into FAST / adopt into exact (needs proof) / monitoring only / drop
~~~

## Where results can land
- Monitoring and measurement (IOReport, counters): immediately, they do not change outputs.
- FAST mode (ANE prefill, ANE draft model): L4 or L2. A draft model on the ANE is safe: speculative decoding keeps the output distribution exact whatever the drafter computes.
- Exact mode: only if bit-identical to C-mode, which the ANE's fp16 numerics almost certainly prevent. SME2 can be exact if it follows cspec rounding.
