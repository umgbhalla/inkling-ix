# Overlap and barrier audit: plain one-token step (main `14f6b62`)

Task #1446, D4 b/e. Read-only audit of `engine/Engine.swift`; no engine edits and no
GPU run. All references are to `engine/Engine.swift` on main `14f6b62` (which includes
the gate overlap from `9b73f40`) and the kernels it names.

Numbers are labelled:

- `[S]` code structure, line numbers, buffer names, grid sizes.
- `[M]` measured in an existing receipt: D1 cut results (#1460, plain position 25,
  one kernel kind left out, 6 pairs per run, 2 runs; parts 2/3 were `clean=0` because of
  other CPU load and are being repeated) and `MK-profile-12bit` stage profile
  (plain position 26, `clean=0`, pre-gate-commit grouping, one encoder per stage, so
  it carries the profiler distortion from the handoff). The handoff's empty-stage-plus-
  barrier range 0.86–0.98 us is also `[M]`.
- `[E]` arithmetic combining those numbers; not a new measurement.

## 0. Scope and conventions

Plain one-token step: `encode` with `active = 0..<1`, `owners == nil`, `drafter == nil`,
`profile == nil`, `onVisit == nil`, packed `layout != nil`, and all optional pipelines
present. The requested positions, 57 and 1150, are both `< KVLayout.block` (4096), so
`visit` takes the one-block path for global layers and

```swift
// Engine.swift:433-434
let overlapGate = owners == nil && active.count == 1 && (!isGlobal || pos < KVLayout.block)
    && layout != nil && pipes["attention_ungated"] != nil && pipes["apply_gate"] != nil
```

is true for all 48 visits. `plan_experts` is not dispatched for one token
(`Engine.swift:487`). `save_history` is not a separate dispatch in this path; its history
stores are fused into `attention_one`/`attention_ungated`, `wo_conv`/`wo_window`, and
`epilogue` (details in §3).

Grid notation: `G × T` is `G` threadgroups of `T` threads. `dispatchThreadgroups(width: G)`
gives `G` groups; `dispatchThreads(width: N, threadsPerThreadgroup: T)` gives `ceil(N/T)`
groups. The M4 Max has 40 GPU cores; the "vs 40" column is threadgroup count compared
with 40 cores, not an occupancy measurement.

A `then()` at `Engine.swift:330-334` is `memoryBarrier(scope: .buffers)` in the timed
engine; `open()` at 335-340 uses one concurrent encoder. In the profile mode it instead
ends and reopens an encoder at the same points, which is the distortion described in the
handoff.

## 1. Layer kinds in one plain token (48 visits)

The 48 visits are prelude 0–5, core 6–17 three times, coda 18–23
(`VisitPlan`, `Engine.swift:18-22,818-825`). Layers `< 20` are NVFP4 (44 visits);
layers 20–23 are MXFP8 (4 visits, coda only). The dispatch structure does not change
between NVFP4 and MXFP8; only the quant/expert kernel names and their weight layouts do.

| kind | visits/token | layers and pass | attention-input path | MoE-input path |
|---|---:|---|---|---|
| K0 | 1 | layer 0 (prelude, blocks empty, local, bank=nil) | empty `then()` at 417; `rms_norm` at 423 | `attn_res_norm` at 467 (boundary) |
| K1 local-nil | 19 | prelude 1–4, core local 6–10/12–16 in pass 0, coda 18–22 | `attn_res_norm` at 403 | `attn_res_norm` at 467/468 |
| K2 global-nil | 4 | 5, 11 pass 0, 17 pass 0, 23 | `attn_res` 3 queries at 407, then 3 `rms_norm` at 419–421 | `attn_res_norm` at 468 |
| K3 local-bank | 20 | core local 6–10/12–16 in passes 1–2 (bank on) | `attn_res` at 407, bank `attn_res` at 412–413, control, 3 `rms_norm` at 419–421 | `attn_res` at 471/472, 1-message control, `rms_norm` at 476 |
| K4 global-bank | 4 | 11 and 17 in passes 1–2 | same bank path; line 407 uses 3 queries and streams are 3 `s` slices | same bank path |

Totals: K0 1 + K1 19 + K2 4 + K3 20 + K4 4 = 48 visits. Bank means the previous
pass's two residual slots (`old` at 820) and is non-nil only on core passes 1 and 2.
`boundary = l % 6 == 0` changes source lists in 467/471 and the epilogue flag, but not
the number or grids of dispatches.

## 2. Every dispatch between two barriers in one visit

### 2.1 Common tail once `moe_x` exists (all kinds, barriers at 484,486,496,498,500,502,520)

| stage | lines | dispatches (grid vs 40 cores) | reads | writes | ending barrier |
|---|---:|---|---|---|---:|
| router gate + x quant | 482–484 | `gemv mlp.gate.weight`: 64×32; `quant_nvfp4` on `moe_x` for l<20: 1×144, or `quant_mxfp8`: 1×72 for l>=20 | `moe_x`, gate weight, (fp8/scale) | `zeta[128]`, `xq[H]` | 484 |
| route | 485–486 | `route`: 1×32 (one core) | `zeta`, `mlp.gate.bias` | `ids[8]`, `gamma[8]` | 486 |
| expert w13 | 495–496 | `expert_nvfp4`/`expert_mxfp8`: 4608×32 | `ids`, `xq`, w13 codes/scales (+ `amax`/`denom` or `ids`/`ids`), fp8 | `h13[8H]` | 496 |
| swiglu | 497–498 | `swiglu`: `dispatchThreads(9216, tpg 256)` = 36×256 | `h13`, `gamma` | `act[8×1152]` | 498 |
| act quant | 499–500 | `quant_nvfp4`: 8×72 (l<20) or `quant_mxfp8`: 2×256 (l>=20) | `act` | `actq[8×1152]` | 500 |
| expert w2 | 501–502 | same expert grid: 4608×32 | `ids`, `actq`, w2 codes/scales, fp8 | `rows[8H]` | 502 |
| epilogue | 518–520 | `epilogue`: `dispatchThreads(2304, tpg 256)` = 9×256 | `rows`, `history(v,3)` lags, `mlp_sconv`, `R[partial]`, `R[7]` (boundary branch skips P arithmetically) | `R[next]`, `history(v,3)` at pos, `moe_out`, `F` | 520 |

`gate` at line 482 is `gemv(..., rows: 128, round: false)`, so its grid is `rows/2 = 64`
groups of 32, whether it uses `windowed` or the `gemv` fallback. `quant_nvfp4` uses
`acrossTokens(..., rows, by: cols/16)`: for the router `rows=1, by=144` → 1×144; for
`act` `rows=8, by=72` → 8×72.

### 2.2 Common projection → attention+gate → apply → wo block (all kinds)

| stage | lines | dispatches (grid vs 40 cores) | reads | writes | ending barrier |
|---|---:|---|---|---|---:|
| projections | 427–440 | local, overlapGate true: `wq_du` 1536×32, `wk_dv` 512×32, `wv_dv` 512×32, `wr_du` 192×32, `attn_sink_proj` 12×32 (total 2764 groups); global adds `k_sconv.weight_proj` 16×32 and `v_sconv.weight_proj` 16×32 (2796). If `overlapGate == false`, also `gate_attn` 1536×32 at 435 (4300/4332) | `xi[0]` (local; all three `xi` aliases) or `xi[0..2]` slices (global/bank), weights/layout | `qraw[3072]`, `kraw[1024]`, `vraw[1024]`, `rel[384]`, `sink[24]`, global `ktap[32]`/`vtap[32]`, and `gate[3072]` iff gate not overlapped | 441 |
| attention + gate | 449/547-554 | `attention_ungated` 24×256; if overlapGate, `gemv gate_attn.weight` 1536×32 in the same stage | qraw,kraw,vraw,history(v,0/1),K/V rows,taps/weights,q scales/proj,sink; takes only 24 groups | `attn[3072]`, `q`, dynamic global `score`, K/V current row, history(v,0/1) at pos; gate writes `gate[3072]` | 555 |
| apply_gate | 556–557 | `apply_gate`: 24×32 | `attn`, `gate` | `attn` (in place, bf-rounded) | 557 |
| wo + conv | 450–461 | `windowed_wo` or `wo_conv`: 1152×32 | `attn`, `history(v,2)` lags, `attn_sconv` taps, layout/weight | `R[7]` (slot A), `history(v,2)` at pos | 461 |

The `wo` region is **not** touched in plain one-token mode: `attentionTogether` uses
`at("wo")` at 572, but the one-token path writes directly to `slot(A)` at 452/458.

### 2.3 Attention input by kind

| kind | stage before ending barrier | lines | dispatches (grid vs 40 cores) | reads | writes |
|---|---|---:|---|---|---|
| K0 | empty then norm | 417, 423–426 | **no dispatch before `then()` at 417**; `rms_norm` 1×256 at 423 | `R[0]`, `attn_norm.weight` | `xi[0]` |
| K1 | attn_res_norm | 402–404, 426 | `attn_res_norm` 1×768 | `R[blocks+partial]`, `attn_queries.(l-1)`, `attn_norm.weight` | `xi[0]` |
| K2 | attn_res then 3 norms | 407, 417, 419–421, 426 | `attn_res` 1×768 with 3 queries; then 3× `rms_norm` 1×256 | `R[blocks+partial]`, `attn_queries.(l-1)`, `s[0..3H]`; `q/k/v_input_norm` | `s[3H]`; `xi[0..2]` |
| K3/K4 | bank stage then control then norms | 407,412–413,414, 415, 645,650,417, 419–421,426 | `attn_res` 1×768 (line 407: 1 query K3, 3 queries K4) + `attn_res` 1×768 (412) + `attn_res` 1×768 (413) in one stage; `pair_norm` 3 dispatches of 1×256 = 3 groups; controller downs 3 dispatches of 32×32 = 96 groups; controller ups 3 dispatches of 9×256 = 27 groups; then 3 `rms_norm` 1×256 | `R[blocks+partial]`, `R[bank]`, query weights; `s`, `msg[0,2,3]`; `pair`; `ctl`; `mixed`; input-norm weights | `s`; `msg[0..4H]`; `pair` slices; `ctl` slices; `mixed`; `xi[0..2]` |

For K3 local bank, `streams` stays all `at("s")` for the control inputs (line 408 only
splits `s` when `isGlobal`), so all three `pair_norm` and three `controller_up`
dispatches read `s[0..H)`, while their `msg`, `pair`, `ctl`, and `mixed` slices differ.
For K4 the three streams read `s` rows 0,1,2. All three dispatches in each of these
stages are independent of each other and have no barrier between them.

### 2.4 MoE input by kind

| kind | stage sequence (barriers) | lines | dispatches (grid vs 40 cores) | reads | writes |
|---|---|---:|---|---|---|
| K0/K1/K2 (bank nil) | one stage, then 469 | 467–469 | `attn_res_norm` 1×768 | `R[blocks+partial(+A)]`, `mlp_queries.l`, `mlp_norm.weight` | `moe_x` |
| K3/K4 (bank non-nil) | 1) `attn_res` → 473; 2) `pair_norm` → 645; 3) `controller down` → 650; 4) `controller_up` → 475; 5) `rms_norm` → 477 | 471/472,473; 643,645; 647,650; 652,475; 476–477 | 1) `attn_res` 1×768; 2) `pair_norm` 1×256; 3) controller down `gemv` 32×32; 4) controller_up 9×256; 5) `rms_norm` 1×256 | 1) `R[blocks+partial(+A)]`, `mlp_queries.l` → `u`; 2) `u`, `msg[1H]` → `pair[2H..4H]`; 3) `pair[2H..4H]`, `controllers.mlp.down_weight` → `ctl[64..128)`; 4) `u`, `msg[1H]`, `ctl[64..128)`, gain/forget → `mixed[1H..2H)`; 5) `mixed[1H..2H)`, `mlp_norm.weight` → `moe_x` | as listed |

Barrier counts per visit in the main path: K0 14 (including the empty barrier 417),
K1 13, K2 14, K3 21, K4 21. The exact `then()` lines are listed in the disposition
table in §5.1.

### 2.5 Non-main fallbacks (for completeness)

- `overlapGate == false` (layout missing, optional pipes missing, or a global visit at
  `pos >= 4096`): line 435 puts `gate_attn` (1536×32) in the projection stage and
  `attend` is called with `gateInput: nil` (line 449). For a one-block global visit the
  kernel is gated `attention_all` (24×256), then barrier 559, no `apply_gate` barrier;
  `wo` follows, barrier 461.
- A global visit with `pos >= 4096` (not positions 57/1150): `blocks = pos/4096+1 > 1`.
  `attend` dispatches `attention_blocks` with `8*n` groups ×256 at line 544, then
  barrier 559, then `attention_join` 24 groups ×32 at line 562, barrier 564, then `wo`
  and barrier 461. `overlapGate` is false, so gate was already computed at line 435 and
  `attention_join` applies the gate in its final output path.
- Multi-owner/chunk paths (lines 444–447, 510–516) and `attentionTogether` are outside
  this plain one-token audit; they are where standalone `save_history` calls exist
  (lines 580, 612–613, 631).

## 3. Dependency table (plain one-token path)

`R[i]` is residual slot `i`; `A = 7`. `history(v,k)` is visit `v`'s stream `k`.
`W:*` is read-only model weights/tables; `layout`/`fp8` are read-only. `K/V` means the
`keys`/`values` buffers at this visit's row offset.

| operation | Engine lines / kernel | reads | writes |
|---|---:|---|---|
| embed (before visit) | 790, `embed` 9×256 | token id, `W:embed.weight` | `u[H]` |
| embed_norm (before visit) | 792, `rms_norm` 1×256 | `u`, `W:embed_norm.weight` | `R[0]` |
| attention input norm/attn_res | 403/407/412/413/423/471, `attn_res_norm`/`attn_res`/`rms_norm` | `R[src]` and `R[bank]`, query weights, norm gains, `s`/`mixed`/`u` as listed in §2 | `xi[0..2]`, `s[3H]`, `msg[4H]`, `u` |
| pair_norm | 643, `pair_norm` 1×256 | `streams[i]` (`s` slice or `u`), `msg[message]` | `pair[message*2H .. +2H]` |
| controller down | 647, `windowed`/`gemv` 32×32 | `pair[message*2H..+2H]`, `W:controllers.*.down_weight` | `ctl[message*64 .. +64]` |
| controller_up | 652, `controller_up` 9×256 | `streams[i]`, `msg[message]`, `ctl[message*64]`, `W:gain/forget` | `mixed[message*H .. +H]` |
| rms_norm (attention/MoE) | 419–421,423,476, `rms_norm` 1×256 | input row, gain weight | `xi[i]` or `moe_x` |
| router gate gemv | 482, `gemv` 64×32 | `moe_x`, `W:mlp.gate.weight` | `zeta[128]` |
| route | 485, `route` 1×32 | `zeta`, `W:mlp.gate.bias` | `ids[8]`, `gamma[8]` |
| quant x | 483, `quant_nvfp4` 1×144 / `quant_mxfp8` 1×72 | `moe_x` | `xq[H]` |
| den projections | 427–440, `windowed`/`gemv` | `xi[0..2]`, `W:*`/layout | `qraw`, `kraw`, `vraw`, `rel`, `sink`, global `ktap`/`vtap`, optional `gate` |
| gate gemv (overlap path) | 554, `gemv` 1536×32 | `xi[0]`, `W:gate_attn.weight` | `gate[3072]` |
| attention_ungated / attention_all | 449/547, `attention_one` 24×256 | `kraw`,`vraw`, `history(v,0/1)` lags, `K/V` rows, conv taps/weights, `ktap`/`vtap`, `qraw`,`rel`, q/rel scales/proj, `sink`; ungated ignores the gate binding (541–542) | `attn[3072]`, `q`, dynamic `score`, `K/V` current row (head%3==0), `history(v,0/1)` at pos |
| apply_gate | 556, `apply_gate` 24×32 | `attn`, `gate` | `attn` (in-place, bf-rounded) |
| wo + conv | 452–459, `windowed_wo`/`wo_conv` 1152×32 | `attn`, `history(v,2)` lags, `W:wo_ud`, `W:attn_sconv`, layout | `R[7]`, `history(v,2)` at pos |
| MoE attn_res/attn_res_norm | 407/412/413/471/467, etc. | `R[src]`, `R[bank]`, `mlp_queries.l`, `mlp_norm.weight` | `s`, `msg`, `u`, `moe_x` |
| expert w13 | 495, `expert_nvfp4`/`expert_mxfp8` 4608×32 | `ids`, `xq`, `W:w13_weight`, scale, `amax`/`denom` (or `ids`), `fp8` | `h13[8H]` |
| swiglu | 497, `swiglu` 36×256 | `h13`, `gamma` | `act[8×1152]` |
| quant act | 499, `quant_nvfp4` 8×72 / `quant_mxfp8` 2×256 | `act` | `actq[8×1152]` |
| expert w2 | 501, same expert kernel 4608×32 | `ids`, `actq`, `W:w2_weight`, scale, `amax`/`denom`, `fp8` | `rows[8H]` |
| epilogue | 518, `epilogue` 9×256 | `rows`, `history(v,3)` lags at pos-3..pos-1, `W:mlp_sconv`, `R[partial]`, `R[7]`; boundary branch uses A only arithmetically | `R[next]`, `history(v,3)` at `pos % PAST`, `moe_out`, `F` |
| save_history | **no dispatch** in plain one-token; kernel `save_history` is used only at 580/612/613/631 in other paths | — | history writes are inside attention (`history(v,0/1)`), wo (`history(v,2)`), epilogue (`history(v,3)`) |
| plan_experts | not dispatched (`active.count > 1` at 487 is false) | — | — |

Notes on aliasing and outputs:

- `F` and `moe_out` are written by the epilogue and are not read by any later stage of
  the same token (`rg` finds only writes in `Engine.swift:519`; check scripts read them
  externally). They still do not let barrier 520 go, because the same epilogue writes
  `R[next]`, which the next visit reads as `R[partial]`/bank/block source.
- The history rings are per visit (`history(v,k)`); later visits of the same token use
  different `v` slices. History writes are consumed by the next token step, not by a
  later visit of this token. The containing kernels also write `attn`, `R[7]`, and
  `R[next]`, which pin their barriers.
- `q`, `qraw`, `score`, `parts` and `wo` are not all live in every path: local one-block
  attention uses threadgroup scores; dynamic global attention writes `score`; `wo` is
  only used by `attentionTogether`. The table lists the union with path qualifiers.

## 4. Existing safe overlaps already in main (baseline, not new)

1. **Gate gemv beside attention** (`433-434`, `449`, `541-542`, `547`, `554-557`).
   `gate_attn` writes `gate`; `attention_ungated` writes `attn` and ignores the binding
   at index 16 because the template is instantiated with `ApplyGate=false`
   (`attention.metal:522-528`). Barrier 555 waits for both before `apply_gate` 556 reads
   both. This is the pattern from `9b73f40`; same bits.
2. **Gate gemv + x quant** (`482-484`). Both read `moe_x`; gate writes `zeta`, quant
   writes `xq`; no barrier between them, barrier 484 waits for both before route
   (reads `zeta`) and expert w13 (reads `xq` after 486).
3. **Multi-message control** (`642-655` with 415). The three `pair_norm` dispatches
   write distinct `pair` slices (`message*2H`), the three downs write distinct `ctl`
   slices (`message*64`), and the three ups write distinct `mixed` slices
   (`message*H`). They are already issued in one barrier interval each.
4. **Global/bank three input norms** (`419-421`) are three independent `1×256` groups
   in one stage; only the barrier 426 after all three is needed before projections.

## 5. Barrier disposition and overlap/barrier-removal candidates

### 5.1 Every `then()` in one visit and whether it can go

| `then()` line | why it exists (read-after-write / write-after-read) | can it go? |
|---:|---|---|
| 414 | control pair_norm at 643 reads `s` (407) and `msg[0,2,3]` (412–413) | no; fusion/reorder would serialize/duplicate control |
| 417 | K3/K4: norms read `mixed` from control_ups; K2: norms read `s` from 407; K0: no dispatch before it | **K0 only: remove** (1 barrier/token). Others: needed |
| 426 | projections read `xi[0..2]` | needed |
| 441 | attention and gate read projection outputs | needed |
| 555 | apply_gate reads `attn` and `gate` | needed; only a fused apply/attention or fused apply/wo would remove it, see below |
| 557 | wo reads `attn` after apply_gate | needed; fusing apply_gate into wo would remove it |
| 559 | non-overlap path: wo reads `attn` after attention | needed |
| 564 | long-global join writes `attn`, caller reads it | needed |
| 461 | MoE input reads `R[7]` written by wo | needed |
| 469 | gate and quant read `moe_x` | needed |
| 473 | MoE pair_norm reads `u` written by attn_res | needed |
| 475 | MoE norm reads `mixed` written by controller_up | needed |
| 477 | gate and quant read `moe_x` | needed |
| 484 | route reads `zeta` from gate; expert w13 reads `xq` from quant | needed (two dependency edges gate→route→expert still need two barriers unless fused) |
| 486 | expert w13 reads `ids` from route | needed |
| 496 | swiglu reads `h13` from expert w13 | needed; fusing expert w13+swiglu removes it |
| 498 | act quant reads `act` from swiglu | needed; fusing swiglu+quant removes it |
| 500 | expert w2 reads `actq` from act quant | needed |
| 502 | epilogue reads `rows` from expert w2 | needed |
| 520 | next visit reads `R[next]` (and final head/drafter reads the final slot) | needed; cannot simply overlap the full next visit (see §5.3) |
| 645 (attention control) | controller down reads `pair` | fusion/recompute only; removes 1 barrier per attention control call |
| 650 (attention control) | controller_up reads `ctl` | needed unless down+up fused |
| 417 (return from control) | rms_norms read `mixed` from controller_up | fusion of up+norm only |
| 645 (MoE control) | controller down reads `pair` | fusion/recompute only |
| 650 (MoE control) | controller_up reads `ctl` | needed unless down+up fused |
| 475 (MoE control) | norm reads `mixed` | fusion of up+norm only |
| 791, 793 (prelude, outside visit) | embed_norm reads `u`; l0 attention norm reads `R[0]` | could be fused with the prelude/l0 norms; see F6 |

### 5.2 Race-free scheduling candidates with no kernel rewrite

#### A1. Delete the empty K0 barrier (Engine.swift:417 for layer 0)

- `visit` for layer 0 has `blocks.isEmpty`, `bank == nil`, `isGlobal == false`: the
  `if !blocks.isEmpty` branch (402/406), the `if let bank` branch (410), and the
  `isGlobal || bank != nil` norms branch (418) are all false. Line 417 has **no
  dispatch** between the previous barrier (embed_norm's line 793, or the previous
  epilogue's 520) and the `then()` at 417. The next dispatch is `rms_norm` at 423, then
  barrier 426.
- Removing 417 only for `blocks.isEmpty && bank == nil` saves **1 barrier/token**
  (≈0.86–0.98 us `[M]` receipt scale → ~0.001 ms/token `[E]`). No buffer changes, bits
  unchanged. The same barrier at 417 is required for every other kind (for K1 the
  `if !blocks.isEmpty && !isGlobal && bank == nil` branch at 402 is true, so the `else`
  containing 417 is skipped and K1 has only barrier 426; K0 is the only case that
  enters the `else` with no dispatch before 417).

#### A2. Move x quant from stage 482–484 into the route stage 485–486

- Current: `[gate gemv (482), quant x (483)] → barrier 484 → [route (485)] → barrier 486`.
- Proposed: `[gate gemv (482)] → barrier 484 → [quant x (483), route (485)] → barrier 486`.
- Race proof: route reads `zeta` (written only by gate) and writes `ids,gamma`; quant reads `moe_x` and writes `xq`; no shared written
  buffer. Gate must finish before route because 484 stays between them. Quant remains
  before expert w13 because 486 stays after it.
- Barriers saved: **0** (two remain, 484 and 486). Hidden one-core time: possible upper
  bound is the router-quant share of `quant_nvfp4` cut 0.53 ms/token `[M]` minus any
  overlap with route; profile has the combined gate+quant stage at 9.7 us and route at
  6.2 us `[M, distorted]`. It is a cheap measure-only probe; it can win only if the
  x-quant was extending the gate stage beyond route length. No kernel change.

#### A3. Cross-visit partial overlap at pass-bank borders (race-free only after splitting)

- For `l17` pass 0/1 → `l6` pass 1/2 (pass loop `Engine.swift:818-825`, `run` at
  799-803), the previous epilogue
  writes `R[3]`/`R[6]` (the bank slots of the new pass), while the new visit's line 407
  reads `R[0],R[1]` and line 412–413 read the bank. Line 407's s write is disjoint from
  the epilogue's `R[next]`, `history(v,3)`, `moe_out`, `F`, so line 407 could run beside
  the previous epilogue if barrier 520 is replaced by a barrier after line 407 (before
  412–413). Similarly, at `l7..l17` bank visits the bank queries at 412–413 read the
  *other* slot pair and are disjoint from the previous epilogue's current pass slot,
  while line 407 depends on it; one can run 412–413 before a replacement barrier and
  407 after it.
- Net barriers saved: **0** (one barrier removed at 520, one inserted to preserve the
  RAW dependence on `R[next]`/bank). More importantly, this **serializes** the attnRes
  dispatches that currently share one barrier interval (line 407 and 412–413 are
  currently concurrent on 3 cores). Using D1 cut `attn_res` 0.51 ms/token and profile
  stage ~10 us `[M, distorted]`, this is expected to be neutral-to-slower because
  `max(t_epi, t_partA) + t_partB` replaces `t_epi + max(t_partA,t_partB)`. Listed for
  completeness as the only cross-border race-free slices; not recommended without a
  probe.

- No other full stage can be moved across a visit border: every visit's attention
  input reads at least one `R` slot written by the previous epilogue (for the final
  visits, the head `attnResNorm` at line 859 reads the final slot), and scratch regions
  (`s`, `msg`, `xi`, `pair`, `ctl`, `mixed`, `u`, `qraw`, `kraw`, `vraw`, `rel`,
  `gate`, `sink`, `ktap`, `vtap`, `attn`, `h13`, `act`, `xq`, `actq`, `rows`, etc.) are
  reused by every visit, creating write-after-read conflicts if two visits overlap.

### 5.3 Barrier-removing fusions/recomputations (require a new kernel or kernel change)

All of these keep the same arithmetic and bit order if the listed roundings are
preserved; none is an engine edit here.

#### F1. Expert w13 + swiglu fusion (remove barrier 496) — measured and rejected below rule

- Lines 495–498. Current:
  `expert w13 (4608 groups, writes h13[8H]) → barrier 496 → swiglu (36 groups, reads
  h13+gamma, writes act[8×1152]) → barrier 498`.
- In the active-count-1 expert kernel, `out = group*4 + tid/8` gives 4 consecutive
  rows of one slot per group (`H = 2304` is divisible by 4, so pairs never cross a
  slot). Each group therefore owns exactly two `(gate,up)` pairs of `h13`, and
  `gamma[slot]` is fixed per group. Keeping `bf(sum)` before the swiglu formula makes
  `act` bit-identical; `h13` is internal scratch (not in the state list in
  `probes/narrow/Extras.swift` or `engine/check.py`); keep the `h13` store if an
  external debug/probe hashes it. Both `expert_nvfp4` and `expert_mxfp8` need the fused
  variant.
- Buffers proving safety: `h13` is written only by 495 and read only by 497 in this
  path; `gamma` and `fp8`/weights are read-only; `act` is written only by 497 and read
  by 499. `rows`/`actq` are untouched.
- **Result from ix-astra (#1471, `probes/megakernel/ix-astra/swiglu/README.md`):**
  all 104 pairs byte-identical `[M]`; both runs dirty from outside CPU load `[M]`.
  Savings per visit in us, AB/BA (pooled): run 1 NVFP4 0.703/0.977 (0.861), MXFP8
  1.781/1.839 (1.793); run 2 NVFP4 1.073/1.264 (1.225), MXFP8 1.315/1.616 (1.411)
  `[M]`. The predeclared reject rule was below 1.5 us in either order; NVFP4 fails in
  both runs and MXFP8 fails in the second. Weighted by 44 NVFP4 and 4 MXFP8 visits:
  0.045 and 0.060 ms/token `[E]`. This is **KILLED** as a standalone item; it saves
  48 barriers but its measured net gain is only 0.7–1.4 us/visit, so it is not in the
  active ranking below.

#### F2. Swiglu + act quant fusion (remove barrier 498) — measured and killed; MX geometry only

- Lines 497–500: `swiglu` writes `act`, barrier 498, then `quant_nvfp4` (8×72) or
  `quant_mxfp8` (2×256) reads `act` and writes `actq`, barrier 500.
- Safe buffers: `h13`/`gamma` are read-only at this point; `act` is produced and
  consumed only here; `actq` is consumed only by expert w2 at 501 after barrier 500.
  The exact fake-quant formula (`quant_nvfp4_row`/`quant_mxfp8_row`, including the
  per-16-block peak reduction and E4M3/E2M1 rounding) must be reproduced with the same
  sum/rounding order.
- **Result from ix-astra (#1471, `probes/flame/light/README.md`):** the exact
  SwiGLU+quant fusion with one worker per 16 NV or 32 MX values **loses 24.18–37.52
  us per visit** `[M]`: each worker computes many transcendental operations in series.
  This rejects that fusion layout for NV and MX. For NV, retain parallel activations
  and preserve the error-sum order rather than fusing the two kernels.
- Separate MX-only geometry note from the same README: `light_mx_simd` gives one SIMD
  group per block (72 groups of 128 threads for the down activation), keeping the
  exponent/clamp/round/scale expressions unchanged. Clean visit-44 whole-visit savings
  7.50/7.31 and 7.97/8.30 us in AB/BA `[M]`; estimated 0.031 ms/token applying it to
  the 4 MX visits `[E]`, full engine run still needed. This does **not** remove barrier
  500 or fuse swiglu; it is a standalone kernel-map change, not an overlap item.

#### F3. Pair_norm recompute/fuse into controller_down (remove barrier 645)

- Lines 642–648 and 643–650 (inside `control`, called at 415 for 3 messages and at 474
  for 1 message). Current `pair_norm` (1×256 per message) writes `pair`, barrier 645,
  controller down `gemv` (32×32) reads `pair` and writes `ctl`, barrier 650.
- Safe buffers: `pair[message*2H]` is produced only by the pair_norm dispatch and read
  only by the corresponding down dispatch; `u`, `s`, `msg` are read-only; `ctl` is
  written by down and read by up. Recompute must reproduce pair_norm's exact 256-thread
  reduction (`simd_sum` per 8 simdgroups, then `part[0..7]` order) and the `bf(...)`
  rounding into `pair` values. Naive 32-thread recompute per down group changes
  reduction order and is not bit-identical; a correct version must emulate the
  256-thread order (for example, 32 lanes cycling the 8 simdgroup partials in exact
  order) or use a different shared-input arrangement.
- Saves **48 barriers/token** (2 control calls × 24 bank visits/token = 48 barrier-645
  removals). D1 cut `pair_norm` is **0.20 ms/token** `[M, clean=0]`; barrier cost is
  ~0.043 ms/token `[E]`. Upper net ceiling ~0.24 ms/token `[E]`, but duplicated
  recomputation in 32 down groups may consume that saving. High risk; exactness proof
  required.

#### F4. Controller_up + rms_norm fusion (remove barriers 417/475)

- Lines 651–655 plus 419–421 (attention control), and 652 plus 476 (MoE control).
  Current `controller_up` (9×256) writes `mixed` slices, barrier 417 or 475, then
  `rms_norm` (1×256) reads `mixed` and writes `xi[i]`/`moe_x`, barrier 426/477.
- Safe buffers: `mixed` slices are produced only by the corresponding `controller_up`
  and read only by the corresponding norm; `streams/u/msg/ctl/weights` read-only.
  The norm must keep the exact 256-thread rms reduction and bf rounding. The existing
  `attn_res_norm` (`stream.metal:284-363`) shows the single-threadgroup shared-array
  fusion pattern, but controller_up currently uses 9 groups ×256 (9 cores) per stream
  while an in-threadgroup fusion would use one group (768 threads or 256 threads with
  multiple outputs per thread), reducing parallelism for the controller_up arithmetic.
- Saves **48 barriers/token** (1 per control call: attention control 24 + MoE control
  24). D1 cut `rms_norm` **0.18 ms/token** (54 stages total; the 48 control norm stages
  are most of it) and `controller_up` **0.27 ms/token** `[M, clean=0]`; upper hidden
  ceiling ~0.18 ms + barrier 0.043 ms = ~0.22 ms/token `[E]`, but controller_up may
  slow down enough to lose. Risk: high; probe needed.

#### F5. Global bank-nil `attn_res` + 3 norms fusion (remove barrier 417 for K2)

- Lines 407 + 419–421, barrier 417 (K2: l5, l11 pass 0, l17 pass 0, l23 = 4 visits).
  Current: `attn_res` (1×768, 3 queries) writes `s[3H]`, barrier 417, 3 `rms_norm`
  (1×256 each) read `s` slices and write `xi[0..2]`, barrier 426.
  For K2 only, `s` is not read after the norms (there is no bank control); a fused
  kernel can compute the 3-query attn_res and the three norms in one threadgroup,
  writing `xi[0..2]` directly and keeping the exact norm reduction/bf rounding.
  Buffers safe: `s` dead after 421; `xi` only consumed by projections after 426; `R`
  read-only. Saves **4 barriers/token** (1 per K2 visit) plus the `s` roundtrip.
  Hidden ceiling is a subset of D1 cut `attn_res` 0.51 ms/token (52 stages) and
  `rms_norm` 0.18 ms/token; about 0.05 ms/token total `[E]`. Risk: low-medium;
  exact-bit norm order is the same challenge as existing `attn_res_norm`.

#### F6. Prelude embed + embed_norm + layer-0 attention norm fusion (remove 3 barriers)

- Lines 790–793 and K0 lines 417,423–426. Current prelude:
  `embed` (9×256) reads token/embed.weight writes `u`; barrier 791; `embed_norm`
  (1×256) reads `u`/embed_norm.weight writes `R[0]`; barrier 793; K0 visit has empty
  barrier 417; `rms_norm` (1×256) reads `R[0]`/attn_norm.weight writes `xi[0]`;
  barrier 426; then projections.
- A fused prelude kernel can compute `u` in shared memory, apply the first bf rounding
  into `R[0]`, then the second norm into `xi[0]`, preserving the exact two reductions
  and bf boundaries. Old barriers at 791, 793, 417 and 426 (four barriers around three
  stages) collapse to one post-fused barrier before projections, net **3 barriers
  saved/token** (one barrier remains before projections), plus two small launches are
  removed. Buffers: `u` dead after embed_norm, `R[0]` written for later residual
  sources and read by the second norm, `xi[0]` read by projections. Estimated total
  small (~0.01 ms/token `[E]`; profile embed 3.5 us, norm stages 3.4 us each `[M,
  distorted]`). Risk: low-medium, exact bf sequence.

#### F7. Apply_gate + wo fusion (remove barrier 557)

- Lines 556–557 and 450–461. Current `apply_gate` (24×32) reads `attn[3072]` and
  `gate[3072]`, writes bf-rounded `attn`; barrier 557; `windowed_wo`/`wo_conv`
  (1152×32) reads `attn`, `history(v,2)`, taps, writes `R[7]`/`history(v,2)`.
- Buffers proving safety: `attn` is produced by attention_ungated (547), `gate` by gate
  gemv (554); barrier 555 already orders both before apply_gate. `wo` reads only
  `attn`, history, taps/layout and writes `R[7]`/history; no other consumer of `attn`
  remains. The fused wo kernel must compute `bf(o.x * sigmoid(g.x))` once per attn
  element before the dense chain to be bit-identical.
- Performance warning: wo is 1152 groups ×32; each group/row lane reads the whole
  3072-wide `attn` vector. Recomputing `sigmoid(gate)` in each of 1152 groups would
  multiply the sigmoid work by about 1152× vs 768 threads in apply_gate; even
  precomputing sigmoid(gate) in gate gemv leaves a 3072-element multiply per group.
  The legacy alternative (compute gate gemv in projection stage and use the gated
  `attention_all` at 547, no apply_gate) was measured 0.44 ms/token slower for short
  text in commit `9b73f40` `[M]`. Saves **48 barriers/token** (1/visit) and could hide
  D1 cut `apply_gate` **0.10 ms/token** `[M, clean=0]` (upper ~0.14 ms/token `[E]`),
  but naive fusion is likely slower; only probe if a way to avoid per-group gate
  duplication is found.

#### F8 (rejected): act quant + expert w2 fusion

- Removing barrier 500 would require either recomputing the whole 1152-wide row
  quantisation inside every expert-w2 group (576 groups share one input row per slot)
  or a cross-group barrier; duplication is ~576× and would dominate. Not a sensible
  fusion. Keep 500.

## 6. Evaluated non-candidates (no race-free overlap without fusion)

- **route** (`485`, 1×32, D1 cut 0.27 ms/token `[M]`): true dependency `gate gemv
  (482) -> route (485) -> expert w13 (495)`. Route reads `zeta` written by gate and
  writes `ids` read by expert; there is no independent heavy stage in the same barrier
  interval, and it cannot move beside gate (RAW on `zeta`) or expert (RAW on `ids`).
  It is 1 threadgroup on 1 core, but changing/widening top-k reduction would risk the
  best-first tie order (`moe.metal:5-28`); standalone widening is a D4b probe, not a
  zero-barrier overlap. The only overlap-style idea would be fusing route into the gate
  gemv (a cross-group reduction over 128 rows; new kernel, exact tie proof needed).
- **pair_norm / rms_norm / controller downs / ups** (`640-657`, `419-421`, `476`):
  every adjacent stage in the control chain has a true dependency:
  `attnRes -> pair_norm -> controller_down -> controller_up -> rms_norm`; MoE bank
  repeats the same chain. No independent heavy stage is ready in the same interval.
  Multi-message dispatches already co-run in their stages. Co-scheduling with an
  unrelated heavy stage would require moving dependent work and is not race-free;
  recompute/fusion candidates F3/F4 are the only barrier-removal routes.
- **attn_res / attn_res_norm** (`403`, `407`, `412-413`, `467-468`, `471-472`):
  `R` slots -> attn_res/attn_res_norm -> control or projections -> downstream.
  `attn_res_norm` already fuses one attn_res and one norm (saving a barrier vs the
  older separate path). Splitting a single attn_res across 3 threadgroups was measured
  earlier at 1.02–1.11× against a 1.3× kill rule and killed (`MK-attnres-split3` in
  `probes/megakernel/ix-metal/README.md`, `[M]`), so widening by itself is not a win.
  No adjacent independent stage exists for co-scheduling; F5 is the only new fusion
  subset (4 visits/token).
- **epilogue** (`518-520`): reads `rows` written by w2, writes `R[next]` read by the
  next visit's attention input (or final head) and `history(v,3)` for the next token.
  There is no same-visit independent work after w2 and before the next visit's first
  stage; `moe_out`/`F` are write-only externally so they cannot be used to move the
  barrier. Cross-border partial overlaps A3 are the only race-free slices and are net
  neutral/negative due to serializing concurrent attnRes groups.
- **save_history**: no standalone dispatch in plain one-token; its stores are inside
  attention (`attention.metal:369-370,398-399`), wo (`whole.metal:107`), and epilogue
  (`stream.metal:273`). History slices are per visit and consumed by the next token,
  not by later visits of this token, but the same kernels write `attn`, `R[7]`, and
  `R[next]` which pin the barriers. No barrier can be removed by treating history
  separately without splitting kernels; keeping the stores inside keeps bits and saves
  a dispatch already.
- **quant x** (`483`): already co-scheduled with gate gemv at 482 (existing overlap
  #2); moving it into route (A2) is the only barrier-neutral reordering. Moving it
  earlier is impossible (`moe_x` comes from 467/476 barrier).
- **quant act** (`499`): serial between swiglu and w2; only F2 fusion removes barrier
  498. Moving it earlier is impossible (`act` comes from swiglu barrier 498).
- **apply_gate** (`556`): already the result of the `9b73f40` overlap; the old gated
  `attention_all` schedule was measured slower. F7 is the only new barrier-removal
  candidate and has the duplicate-sigmoid cost warning above.

## 7. Ranked list by barriers removed + one-core time hidden (D1-cut weighted)

Ranking uses the #1460 cut numbers as the measured ceiling for hiding a kernel stage
(`[M, clean=0]` for parts 2/3; repeated) and 0.86–0.98 us per removed barrier `[M]`
receipt (48 barriers ≈ 0.041–0.047 ms/token `[E]`). "Hidden ceiling" is not a promise;
fused kernels add work and may lose parallelism. Bars/token counts are exact `[S]` for
the plain positions 57/1150.

| rank | item | barriers/token | hidden/cut ceiling (ms/token) | rough upper bound (ms/token) | needs kernel change? | notes |
|---:|---|---:|---:|---:|---|---|
| 1 | F3 pair_norm → controller_down (645) | 48 | pair_norm 0.20 `[M]` | 0.24 | yes | exact 256-thread norm order required; duplicate recompute in 32 down groups may eat the win |
| 2 | F4 controller_up + rms_norm (417/475) | 48 | rms_norm 0.18 `[M]` (control stages) | ~0.22 | yes | controller_up currently 9×256/stream; single-group fusion may lose 3–9× core parallelism; probe carefully |
| 3 | F7 apply_gate + wo (557) | 48 | apply_gate 0.10 `[M]` | ~0.14 | yes | naive per-group sigmoid duplicate is expensive; legacy gated attention_all was 0.44 ms worse `[M]`; only if gate duplication is solved |
| 4 | A2 move x quant into route stage (482–486) | 0 | router quant share ≤0.12 `[E]`; profile stage 9.7 us vs route 6.2 us `[M, distorted]` | ≤0.12, likely 0–0.05 | no | two barriers unchanged; only wins if x-quant was extending gate stage; cheap paired probe |
| 5 | F5 global banknil attn_res + 3 norms (417, 4 visits) | 4 | attn_res cut 0.51 across 52 stages; subset ~0.04–0.05 `[E]` | ~0.05–0.06 | yes | only 4 K2 visits/token; low-medium risk; s roundtrip removed |
| 6 | F6 embed + embed_norm + K0 attn norm (791,793,417) | 3 | prelude small stages ~0.01 `[M]`/`[E]` | ~0.013 | yes | removes two small launches + three barriers; exact two bf/norm steps |
| 7 | A1 delete empty K0 barrier (417) | 1 | 0 | ~0.001 | no | pure safe cleanup; 1 barrier/token |

Measured rejections after #1471 (kept out of the active ranking):

- F1 expert w13 + swiglu: 48 barriers, but ix-astra measured 0.7–1.4 us/visit
  (weighted 0.045–0.060 ms/token `[E]`), below its 1.5 us/visit kill rule; KILLED.
- F2 swiglu + act quant: 48 barriers, but the exact fusion layout lost 24.18–37.52
  us/visit `[M]`; KILLED. The separate MX-mapping (`light_mx_simd`, not a barrier
  fusion) has estimated ~0.031 ms/token `[E]` and needs a full engine run.

Standalone sizes not ranked as overlaps (no race-free overlap in the current graph, so
they need D4b width/kernel work rather than a barrier change):

- route: 0.27 ms/token cut `[M]`, 1×32 on one core; only gate->route->expert
  dependency, cannot hide beside a heavy stage.
- attn_res 0.51 ms/token and attn_res_norm 0.40 ms/token cut `[M]`: serial attention
  input; multi-threadgroup attn_res split was killed earlier; only the 4-visit K2
  fusion subset is listed above.
- mlp.down 0.20 ms/token cut `[M]`: 32×32 groups; F3 removes its upstream barrier only;
  it cannot overlap its own effective controller chain.
- epilogue 0.14 ms/token cut `[M]`: pinned by `rows` in and `R[next]` out; no safe
  adjacent overlap beyond the rejected A3 partial slices.
- save_history: no plain one-token dispatch; already fused into attention/wo/epilogue.
- MX down quant mapping (`light_mx_simd`, 72×128): not an overlap/barrier item, ~0.031
  ms/token `[E]` pending a full engine run.
