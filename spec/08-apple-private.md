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
| PV-ANE | Neural Engine via _ANEClient / _ANECompiler / Espresso e5rt | extra matmul engine for prefill or draft model, power efficiency | maderix/ANE, Orion (arXiv 2603.06728), mweinbach/ane, ANEForge (arXiv 2606.17090), ane-infer; ANE architecture paper (arXiv 2606.22283) | fp16 only numerics, not C-mode exact; breaks on updates; low utilisation reported (5–9% in maderix wiki) |
| PV-IOREPORT | IOReport energy + bandwidth channels | joules/token, DRAM power, GPU power without sudo | macmon, mactop, macpow, actop | some channels broke on newer macOS [S macmon notes] |
| PV-COUNTERS | AGXGPURawCounter / Metal counter sets | per-kernel occupancy, cache hit rates, stall reasons | Instruments; Asahi AGX docs | private; schema unknown |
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
