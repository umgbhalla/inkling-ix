"""Candidate schedules for cut-check on main engine/.

Called by build.sh on the disposable cut Engine.swift copy. Adds the matrix-form
5-bit head screen for checks of 4..8 tokens, with two candidate-capacity modes:
  head-matrix      cap HEAD_CAP=16384; overflow falls back to the full head.
  head-matrix-all  cap VOCAB (whole vocabulary); all survivors go through the
                   exact BF16 gather; full fallback only on nonfinite/bad norm
                   (or an empty candidate list). Certificate unchanged.
Side-by-side reduce/compact/gather+fallback/pick use separate per-token buffers
(four batched post-screen stages).
"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(a, b, n=1):
    global s
    # main already contains the matrix head screen; keep this lab patch only on older engine copies.
    if "headPartial = make(128 * 4)" not in s and (
        a.startswith("private struct HeadPickArgs")
        or a.startswith("        headPartial = make(128 * 4)")
        or (a.startswith("    private func p32") and "HeadMatrixArgs" in b)
        or a.startswith("                if screen { screenHeads")
    ):
        return
    assert s.count(a) == n, (a[:100], s.count(a))
    s = s.replace(a, b)


sub(
    'private struct HeadPickArgs { var rows: UInt32; var cap: UInt32 }',
    'private struct HeadPickArgs { var rows: UInt32; var cap: UInt32 }\n'
    'private struct HeadMatrixArgs { var rows, nb, yStride, tokens: UInt32 }',
)
sub(
    '''        headPartial = make(128 * 4)
        headIds = make(HEAD_CAP * 4)
        headCand = make(HEAD_CAP * 4)
        headLogits = make(VOCAB * 4)
        headHnorm = make(4 * headBatch)
        headCtrl = make(20 * headBatch)
        headFargs = make(12)
        let headCtrlP = headCtrl.contents().bindMemory(to: UInt32.self, capacity: 5 * headBatch)
        for i in 0..<headBatch {
            headCtrlP[5 * i + 1] = 1
            headCtrlP[5 * i + 2] = 1
        }
        let headFargsP = headFargs.contents().bindMemory(to: UInt32.self, capacity: 3)
        headFargsP[1] = 1; headFargsP[2] = 1''',
    '''        headPartial = make(128 * 4 * headBatch)
        headIds = make(VOCAB * 4 * headBatch)
        headCand = make(VOCAB * 4 * headBatch)
        headLogits = make(VOCAB * 4 * headBatch)
        headHnorm = make(4 * headBatch)
        headCtrl = make(20 * headBatch)
        headFargs = make(12 * headBatch)
        let headCtrlP = headCtrl.contents().bindMemory(to: UInt32.self, capacity: 5 * headBatch)
        for i in 0..<headBatch {
            headCtrlP[5 * i + 1] = 1
            headCtrlP[5 * i + 2] = 1
        }
        let headFargsP = headFargs.contents().bindMemory(to: UInt32.self, capacity: 3 * headBatch)
        for i in 0..<headBatch {
            headFargsP[3 * i + 1] = 1
            headFargsP[3 * i + 2] = 1
        }''',
)
helper = '''
    /// Matrix-form certified 5-bit head for a batch of 4..8 check tokens.
    /// Side-by-side reduce/compact/gather+fallback/pick use separate token buffers.
    private func matrixHeads(_ batch: Range<Int>, _ first: Int) {
        let n = batch.count
        let capacity = Cut.on("head-matrix-all") ? VOCAB : HEAD_CAP
        let capBytes = capacity * 4
        let yStride = UInt32(arena.size / 4)
        for (j, idx) in batch.enumerated() {
            group("head_hnorm", [at("y"), (headHnorm, j * 4), (headCtrl, j * 20)],
                  none, 1, by: 256, token: idx)
        }
        then()
        bind("head_screen_matrix", [(headCodes, 0), (headScales, 0), (headErr, 0), at("y"),
                                    (headHnorm, 0), (headLow, 0), (headHigh, 0)],
             HeadMatrixArgs(rows: UInt32(VOCAB), nb: UInt32(72), yStride: yStride, tokens: UInt32(n)),
             token: batch.lowerBound)
        enc.dispatchThreadgroups(MTLSize(width: (VOCAB + 127) / 128, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        then()
        for j in 0..<n {
            group("head_reduce_max", [(headLow, j * VOCAB * 4), (headPartial, j * 128 * 4),
                                      (headCtrl, j * 20), (headFargs, j * 12)],
                  HeadReduceArgs(rows: UInt32(VOCAB)), 128, by: 256, token: 0)
        }
        then()
        for j in 0..<n {
            group("head_compact", [(headHigh, j * VOCAB * 4), (headPartial, j * 128 * 4),
                                   (headIds, j * capBytes), (headCtrl, j * 20),
                                   (headLow, j * VOCAB * 4), (headFargs, j * 12)],
                  HeadCompactArgs(rows: UInt32(VOCAB), cap: UInt32(capacity), ng: 128), 128, by: 256, token: 0)
        }
        then()
        for (j, idx) in batch.enumerated() {
            bind("head_gather", [weight("unembed.weight"), at("y"),
                                 (headIds, j * capBytes), (headCtrl, j * 20),
                                 (headCand, j * capBytes)],
                 HeadGatherArgs(cols: UInt32(H)), token: idx)
            enc.dispatchThreadgroups(indirectBuffer: headCtrl, indirectBufferOffset: j * 20,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        for (j, idx) in batch.enumerated() {
            bind("head_full_fallback", [weight("unembed.weight"), at("y"),
                                        (headLogits, j * VOCAB * 4), (headCtrl, j * 20)],
                 HeadFallbackArgs(cols: UInt32(H), cap: UInt32(capacity)), token: idx)
            enc.dispatchThreadgroups(indirectBuffer: headFargs, indirectBufferOffset: j * 12,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        then()
        for (j, idx) in batch.enumerated() {
            let home = owners?[idx].lane ?? lane
            let log = home * cap + (owners?[idx].pos ?? first + idx)
            let tok: Ref = j == n - 1 ? (token, home * 4) : (headHnorm, j * 4)
            group("head_pick", [(headCand, j * capBytes), (headIds, j * capBytes),
                                (headLogits, j * VOCAB * 4), (headCtrl, j * 20),
                                tok, (generated, log * 4)],
                  HeadPickArgs(rows: UInt32(VOCAB), cap: UInt32(capacity)), 1, by: 256, token: 0)
        }
    }
'''
sub(
    '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
    helper + '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
)
sub(
    '''                if screen { screenHeads(after: pos) } else { fullHeads(after: pos) }''',
    '''                let useMatrix = (Cut.on("head-matrix") || Cut.on("head-matrix-all"))
                    && headAvailable && tiled && owners == nil
                    && count >= 4 && count <= headBatch && n == count && t == 0
                    && (pipes["head_screen_matrix"].map { $0.threadExecutionWidth == 32 && $0.maxTotalThreadsPerThreadgroup >= 512 } ?? false)
                if useMatrix {
                    matrixHeads(batch, first)
                    break
                }
                if screen { screenHeads(after: pos) } else { fullHeads(after: pos) }''',
)

# ---------------------------------------------------------------------------
# stay-controller (lab): replace the controller stages of a bank visit with one
# persistent kernel (4 groups x 768 threads, bounded grid barriers, sticky
# failed flag). Plain one-token only; no engine edit.
sub(
    'private var cb: MTLCommandBuffer!\n    private var enc: Cut!',
    'private var cb: MTLCommandBuffer!\n    private var enc: Cut!\n'
    '    var stayState: MTLBuffer?',
)
sub(
    'private struct ResArgs {',
    'private struct StayArgs { var m0: ResArgs; var m1: ResArgs; var m2: ResArgs; var flags: UInt32; var spin: UInt32 }\n'
    '    private struct ResArgs {',
)
sub(
    '        cb = queue.makeCommandBuffer()!\n        open()',
    '        cb = queue.makeCommandBuffer()!\n'
    '        if Cut.on("stay-controller") {\n'
    '            let b = device.makeBuffer(length: 64, options: .storageModeShared)!\n'
    '            memset(b.contents(), 0, 64)\n'
    '            stayState = b\n'
    '        } else { stayState = nil }\n'
    '        open()',
)
sub(
    '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
    '    func stayCounters() -> (failed: Int, timeouts: Int, passed: Int, entered: Int) {\n'
    '        guard let b = stayState else { return (0, 0, 0, 0) }\n'
    '        let p = b.contents().bindMemory(to: UInt32.self, capacity: 16)\n'
    '        return (Int(p[2]), Int(p[4]), Int(p[3]), Int(p[5]))\n'
    '    }\n'
    '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
)
old_visit = '''        } else {
            if !blocks.isEmpty {
                attnRes(blocks + [partial], weight("attn_res.attn_queries.\\(l - 1)"), isGlobal ? 3 : 1,
                        at("s"), pair: foldAttention ? 0 : nil)
                if isGlobal { streams = (0..<3).map { at("s", $0 * H) } }
            }
            if let bank {  // messages: 0 attn, 1 mlp, 2 k, 3 v
                let row = 2 * (l - 6) * H * 4
                // The main query writes both message halves. Pair 1 survives until the MLP controller.
                attnRes(bank, weight("middle_cycle_cross_pass_queries", row), 2, at("msg"), pair: fold ? 0 : nil)
                attnRes(bank, weight("middle_cycle_cross_pass_kv_queries", row), 2, at("msg", 2 * H),
                        pair: foldAttention ? 2 : nil)
                then()
                streams = control(L, [("attn", 0), ("k", 2), ("v", 3)], streams, normed: foldAttention)
            }
            then()
            if isGlobal || bank != nil {
                for (i, n) in ["q", "k", "v"].enumerated() {
                    norm(streams[i], L + (isGlobal ? "\\(n)_input_norm.weight" : "attn_norm.weight"), xi[i])
                }
            } else {
                norm(streams[0], L + "attn_norm.weight", xi[0])
            }
        }'''
new_visit = '''        } else if Cut.on("stay-controller"), let selectedBank = bank, owners == nil, active.count == 1,
                  fold, let state = stayState, let sp = pipes["stay_controller"],
                  sp.threadExecutionWidth == 32, sp.maxTotalThreadsPerThreadgroup >= 768 {
            let row = 2 * (l - 6) * H * 4
            let flags: UInt32 = (isGlobal ? 1 : 0) | (foldAttention ? 2 : 0)
            let spin = UInt32(ProcessInfo.processInfo.environment["IX_SPIN_LIMIT"] ?? "") ?? 10000
            let args = StayArgs(m0: ResArgs(blocks + [partial], nil, isGlobal ? 3 : 1),
                                m1: ResArgs(selectedBank, nil, 2), m2: ResArgs(selectedBank, nil, 2),
                                flags: flags, spin: spin)
            bind("stay_controller", [(state, 0), at("R"), at("s"), at("msg"), at("pair"), at("ctl"),
                                     at("mixed"), at("xi"),
                                     weight("attn_res.attn_queries.\\(l - 1)"),
                                     weight("middle_cycle_cross_pass_queries", row),
                                     weight("middle_cycle_cross_pass_kv_queries", row),
                                     weight(L + "controllers.attn.down_weight"),
                                     weight(L + "controllers.k.down_weight"),
                                     weight(L + "controllers.v.down_weight"),
                                     weight(L + "controllers.attn.gain_weight"),
                                     weight(L + "controllers.k.gain_weight"),
                                     weight(L + "controllers.v.gain_weight"),
                                     weight(L + "controllers.attn.forget_weight"),
                                     weight(L + "controllers.k.forget_weight"),
                                     weight(L + "controllers.v.forget_weight"),
                                     weight(L + (isGlobal ? "q_input_norm.weight" : "attn_norm.weight")),
                                     weight(L + (isGlobal ? "k_input_norm.weight" : "attn_norm.weight")),
                                     weight(L + (isGlobal ? "v_input_norm.weight" : "attn_norm.weight"))],
                 args, token: 0)
            enc.dispatchThreadgroups(MTLSize(width: 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
        } else {
            if !blocks.isEmpty {
                attnRes(blocks + [partial], weight("attn_res.attn_queries.\\(l - 1)"), isGlobal ? 3 : 1,
                        at("s"), pair: foldAttention ? 0 : nil)
                if isGlobal { streams = (0..<3).map { at("s", $0 * H) } }
            }
            if let bank {  // messages: 0 attn, 1 mlp, 2 k, 3 v
                let row = 2 * (l - 6) * H * 4
                // The main query writes both message halves. Pair 1 survives until the MLP controller.
                attnRes(bank, weight("middle_cycle_cross_pass_queries", row), 2, at("msg"), pair: fold ? 0 : nil)
                attnRes(bank, weight("middle_cycle_cross_pass_kv_queries", row), 2, at("msg", 2 * H),
                        pair: foldAttention ? 2 : nil)
                then()
                streams = control(L, [("attn", 0), ("k", 2), ("v", 3)], streams, normed: foldAttention)
            }
            then()
            if isGlobal || bank != nil {
                for (i, n) in ["q", "k", "v"].enumerated() {
                    norm(streams[i], L + (isGlobal ? "\\(n)_input_norm.weight" : "attn_norm.weight"), xi[i])
                }
            } else {
                norm(streams[0], L + "attn_norm.weight", xi[0])
            }
        }'''
sub(old_visit, new_visit)

# ---------------------------------------------------------------------------
# Local attention team labs: single-block local visits save barriers or the
# wide top loop, same arithmetic and order. See attention_team_variants.metal.
sub(
    '        let team = "attention_team_" + (isGlobal ? "global" : "local")',
    '''        let team = !isGlobal && Cut.on("team-trim") ? "attention_team_local_trim"
            : !isGlobal && Cut.on("team-top") ? "attention_team_local_top"
            : "attention_team_" + (isGlobal ? "global" : "local")''',
)

# ---------------------------------------------------------------------------
# Prompt experiments (cut-check): tile shape for gemm_prompt32 and chunk 512.
# prompt-tile64: one threadgroup computes 8 rows x 64 tokens with the same 16
# chains and 32 KiB partial sums (16 * 1 * 8 * 32 * 8 = 32768 B); each weight
# tile is reused across eight token tiles. Same kernel order and bits.
sub(
    '''        let tile = rows > 128 && rows % 32 == 0 ? 32 : 8  // small matrices need more, smaller groups
        let prompt = "gemm_prompt\\(tile)"''',
    '''        let tile = rows > 128 && rows % 32 == 0 ? 32 : 8  // small matrices need more, smaller groups
        if tile == 32, Cut.on("prompt-tile64"), let wide = pipes["gemm_prompt8x64"],
           wide.threadExecutionWidth == 32, wide.maxTotalThreadsPerThreadgroup >= 512,
           wide.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength,
           rows % 8 == 0, active.count % 64 == 0, chunk % 64 == 0 {
            bind("gemm_prompt8x64", [weight(matrix), x, y],
                 SIMD4(UInt32(cols), output.rawValue, UInt32(arena.size / 4), UInt32(active.count)), token: 0)
            enc.dispatchThreadgroups(MTLSize(width: rows / 8, height: active.count / 64, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            return
        }
        let prompt = "gemm_prompt\\(tile)"''',
)
sub(
    '    func finalState(_ t: Int)',
    '''    /// Coda residual slot of token t of a chunk (for prompt steps with no head).
    func labResidual(_ t: Int) -> UnsafeRawPointer {
        let r = slot(4)
        return UnsafeRawPointer(r.0.contents() + r.1 + t * arena.size)
    }
    func finalState(_ t: Int)''',
)
import os
if os.environ.get("CUT_CHUNK512") == "1":
    sub('static let window = 1024, chunk = 256', 'static let window = 1024, chunk = 512')
    sub('let chunk = min(chunk, max(1, 1 << 30 / arena.size))',
        'let chunk = min(chunk, max(1, 1 << 31 / arena.size))')

open(p, 'w').write(s)
