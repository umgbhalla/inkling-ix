# Engine.swift binding recipe — certified 5-bit head (`engine/kernels/head_screen.metal`)

Drop-in replacement for the raw head block in `Engine.step(pos:head:)` (the
`gemv("unembed.weight", at("y"), ...)` + `argmax_part` + `argmax_final` path).
Kernels are in `engine/kernels/head_screen.metal` (compiles cleanly with
`xcrun metal -O2 -fno-fast-math -I engine/kernels`). `engine/*.swift` is left to ix-lean.
Validated by `probes/metal-undoc/head_screen_engine_probe.swift` (single concurrent encoder +
`memoryBarrier(scope: .buffers)` per token) and `head_screen_engine_e2e.py`: 471/471 exact greedy,
471/471 corrupted-table fallback, clean ixprobe run `METAL-perf2-headscreen-engine`.

## Table files (built once, ~25 s CPU)
Use `ref/ixref/head_screen.py`'s `build_table(model_safetensors, out_dir, rows=200058, bits=5)`:
- `meta.json` also carries `unembed_fingerprint` (SHA256 of shape + fixed 9x4KiB unembed sample);
  Engine refuses a mismatch and falls back to the full head if the table is missing.
- `codes.bin` 275,116,128 B (200058 × 72 × 20 B)
- `scales.bin` 28,808,352 B (fp16 bits)
- `rowerr.bin` 800,232 B (float32 conservative row error, rounded up)
Total 316.9 MB (vs 922 MB raw unembed). Load into `MTLBuffer`s once at Engine init (shared storage;
memcpy from files, or page-aligned bytesNoCopy).

## New Engine buffers
```swift
let headCodes, headScales, headErr: MTLBuffer          // table files (317 MB total)
let headLow, headHigh: MTLBuffer                       // rows*4 B each (0.8 MB)
let headPartial: MTLBuffer                             // 128*4 B (512 B)
let headIds, headCand: MTLBuffer                       // cap=16384: 64 KB each
let headLogits: MTLBuffer                              // rows*4 B (0.8 MB)
let headHnorm: MTLBuffer                               // 4 B
let headCtrl: MTLBuffer                                // 20 B: ctrl[0..4]; init [0,1,1,0,0]
let headFargs: MTLBuffer                               // 12 B: init [0,1,1] (indirect fallback args)
```
MSL arg structs (same field order in Swift, 4-byte fields):
```swift
struct HeadScreenArgs   { var rows: UInt32; var nb: UInt32 }        // rows=200058, nb=72
struct HeadReduceArgs   { var rows: UInt32 }
struct HeadCompactArgs  { var rows: UInt32; var cap: UInt32; var ng: UInt32 } // cap=16384, ng=128
struct HeadGatherArgs   { var cols: UInt32 }                       // 2304
struct HeadFallbackArgs { var cols: UInt32; var cap: UInt32 }
struct HeadPickArgs     { var rows: UInt32; var cap: UInt32 }
```

## Head block in `step(pos:head:)` (inside the existing concurrent encoder)
```swift
attnRes(blocks + [partial], weight("attn_res.output_query"), 1, at("u")); then()
norm(at("u"), "norm.weight", at("y")); then()

// 1. GPU-only outward hnorm (ctrl[4] records non-finite y/norm)
groups("head_hnorm", [at("y"), (headHnorm, 0), (headCtrl, 0)], none, 1, by: 256); then()
// 2. fast-packed 5f screen (rows threadgroups x 32 lanes)
groups("head_screen5f", [(headCodes, 0), (headScales, 0), (headErr, 0), at("y"),
                         (headHnorm, 0), (headLow, 0), (headHigh, 0)],
       HeadScreenArgs(rows: 200058, nb: 72), VOCAB, by: 32); then()
// 3. parallel max over low; resets count/fallback/fargs
groups("head_reduce_max", [(headLow, 0), (headPartial, 0), (headCtrl, 0), (headFargs, 0)],
       HeadReduceArgs(rows: 200058), 128, by: 256); then()
// 4. compact survivors (non-finite / overflow set ctrl[3] and fargs[0]=rows)
groups("head_compact", [(headHigh, 0), (headPartial, 0), (headIds, 0), (headCtrl, 0),
                        (headLow, 0), (headFargs, 0)],
       HeadCompactArgs(rows: 200058, cap: 16384, ng: 128), 128, by: 256); then()
// 5. indirect gather: 32 lanes, exact engine gemv accumulation order
bind("head_gather", [weight("unembed.weight"), at("y"), (headIds, 0), (headCtrl, 0),
                     (headCand, 0)], HeadGatherArgs(cols: 2304))
enc.dispatchThreadgroups(indirectBuffer: headCtrl, indirectBufferOffset: 0,
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
then()
// 6. guarded full-head fallback, indirect grid = 0 normally (fargs[0]=0), rows on fallback
bind("head_full_fallback", [weight("unembed.weight"), at("y"), (headLogits, 0),
                            (headCtrl, 0)], HeadFallbackArgs(cols: 2304, cap: 16384))
enc.dispatchThreadgroups(indirectBuffer: headFargs, indirectBufferOffset: 0,
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
then()
// 7. pick candidate argmax or full fallback; writes token[0] and generated[pos]
groups("head_pick", [(headCand, 0), (headIds, 0), (headLogits, 0), (headCtrl, 0),
                     (token, 0), (generated, pos * 4)],
       HeadPickArgs(rows: 200058, cap: 16384), 1, by: 256)
```
`bind` here is the existing private helper in `Engine.swift` (buffers then args bytes last); add an
indirect-dispatch helper for steps 5/6.

## Correctness/semantics
- `head_pick` tie-breaks to lower token id; greedy only (softcap is monotone and skipped like the
  current `argmax_final`; sampling/softcap+T+seeded-Gumbel path exists in `head_screen.metal` /
  `head_screen_cli.swift`).
- Fallback condition: non-finite y/hnorm (`ctrl[4]`), non-finite bounds or count overflow (`ctrl[3]`),
  count == 0 or > cap. Guarded fallback dispatch uses `headFargs` (0 groups when clean) and computes
  full bf16 logits using the same 32-lane float2 order as `dense.metal` `gemv`.
- Validated on 471 real positions (`chat+prose+code`): 471/471 greedy tokens match CPU full-head
  reference; corrupted-table `rowerr[0]=NaN` forces fallback 471/471 and still matches 471/471.
- Engine-style timing per token (single concurrent encoder, 7 dispatches+barriers, includes
  hnorm/pick/empty fallback): ~1.08–1.17 ms GPU vs ~1.8 ms raw bf16 head baseline (probe); full
  engine tok/s gain to be measured after wiring (validate with engine/check.py).
