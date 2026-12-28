"""Candidate schedule for 2..8-token checks on pk/plain-step 929e40e.

Called by build.sh on the disposable cut Engine.swift copy. The single variant
`wo-conv-check` folds the output projection, static short conv, and history store
into one kernel, removing conv_static's stage/barrier and save_history (which
currently shares the next stage only after conv's barrier).
"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a[:100], s.count(a))
    s = s.replace(a, b)


sub(
    'private struct HeadPickArgs { var rows: UInt32; var cap: UInt32 }',
    'private struct HeadPickArgs { var rows: UInt32; var cap: UInt32 }\n'
    'private struct ConvStepArgs { var cols, packedRows, stride, tokens, pos: UInt32 }',
)

old = '''        then()
        gemv(a + "wo_ud.weight", at("attn"), at("wo"), rows: H, cols: 3072)
        then()
        threads("conv_static", [at("wo"), hist(2), weight(L + "attn_sconv.weight"), slot(7)],
                (UInt32(pos), span, UInt32(n)), n * H, token: 0)
        then()
        saveHistory(at("wo"), hist(2), pos)'''
new = '''        then()
        let fusedWoConv = Cut.on("wo-conv-check") && n >= 2 && n <= 8
        let convStride = UInt32(arena.size / 4)
        if fusedWoConv, n >= 4, let laneTable, let m = laneTable.matrices[a + "wo_ud.weight"],
           m.rows == H, m.cols == 3072, let lp = pipes["lane_step_wo_conv"],
           lp.threadExecutionWidth == 32, lp.maxTotalThreadsPerThreadgroup >= 512 {
            let args = ConvStepArgs(cols: 3072, packedRows: UInt32(m.packed),
                                    stride: convStride, tokens: UInt32(n), pos: UInt32(pos))
            bind("lane_step_wo_conv", [(laneTable.compact, m.compact), at("attn"), slot(7)],
                 args, token: active.lowerBound)
            enc.setBuffer(laneTable.map, offset: m.map, index: 4)
            let h = hist(2); enc.setBuffer(h.0, offset: h.1, index: 5)
            let w = weight(L + "attn_sconv.weight"); enc.setBuffer(w.0, offset: w.1, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: H / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            then()
            return
        }
        if fusedWoConv, H % 16 == 0, let gp = pipes["gemm_step_wo_conv"],
           gp.threadExecutionWidth == 32, gp.maxTotalThreadsPerThreadgroup >= 512 {
            let args = ConvStepArgs(cols: 3072, packedRows: 1,
                                    stride: convStride, tokens: UInt32(n), pos: UInt32(pos))
            bind("gemm_step_wo_conv", [weight(a + "wo_ud.weight"), at("attn"), slot(7)],
                 args, token: active.lowerBound)
            let h = hist(2); enc.setBuffer(h.0, offset: h.1, index: 4)
            let w = weight(L + "attn_sconv.weight"); enc.setBuffer(w.0, offset: w.1, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: H / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            then()
            return
        }
        gemv(a + "wo_ud.weight", at("attn"), at("wo"), rows: H, cols: 3072)
        then()
        threads("conv_static", [at("wo"), hist(2), weight(L + "attn_sconv.weight"), slot(7)],
                (UInt32(pos), span, UInt32(n)), n * H, token: 0)
        then()
        saveHistory(at("wo"), hist(2), pos)'''
sub(old, new)
open(p, 'w').write(s)

# ---------------------------------------------------------------------------
# head-matrix: matrix-form 5-bit head screen for checks of 4..8 tokens, with
# reduce/compact/gather+fallback/pick side by side (separate buffers per token).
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
        headIds = make(HEAD_CAP * 4 * headBatch)
        headCand = make(HEAD_CAP * 4 * headBatch)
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
                                   (headIds, j * HEAD_CAP * 4), (headCtrl, j * 20),
                                   (headLow, j * VOCAB * 4), (headFargs, j * 12)],
                  HeadCompactArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP), ng: 128), 128, by: 256, token: 0)
        }
        then()
        for (j, idx) in batch.enumerated() {
            bind("head_gather", [weight("unembed.weight"), at("y"),
                                 (headIds, j * HEAD_CAP * 4), (headCtrl, j * 20),
                                 (headCand, j * HEAD_CAP * 4)],
                 HeadGatherArgs(cols: UInt32(H)), token: idx)
            enc.dispatchThreadgroups(indirectBuffer: headCtrl, indirectBufferOffset: j * 20,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        for (j, idx) in batch.enumerated() {
            bind("head_full_fallback", [weight("unembed.weight"), at("y"),
                                        (headLogits, j * VOCAB * 4), (headCtrl, j * 20)],
                 HeadFallbackArgs(cols: UInt32(H), cap: UInt32(HEAD_CAP)), token: idx)
            enc.dispatchThreadgroups(indirectBuffer: headFargs, indirectBufferOffset: j * 12,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        then()
        for (j, idx) in batch.enumerated() {
            let home = owners?[idx].lane ?? lane
            let log = home * cap + (owners?[idx].pos ?? first + idx)
            let tok: Ref = j == n - 1 ? (token, home * 4) : (headHnorm, j * 4)
            group("head_pick", [(headCand, j * HEAD_CAP * 4), (headIds, j * HEAD_CAP * 4),
                                (headLogits, j * VOCAB * 4), (headCtrl, j * 20),
                                tok, (generated, log * 4)],
                  HeadPickArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP)), 1, by: 256, token: 0)
        }
    }
'''
sub(
    '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
    helper + '    private func p32(_ x: Int) -> UInt32 { UInt32(x) }',
)
sub(
    '''                if screen { screenHeads(after: pos) } else { fullHeads(after: pos) }''',
    '''                let useMatrix = Cut.on("head-matrix") && headAvailable && tiled && owners == nil
                    && count >= 4 && count <= headBatch && n == count && t == 0
                    && (pipes["head_screen_matrix"].map { $0.threadExecutionWidth == 32 && $0.maxTotalThreadsPerThreadgroup >= 512 } ?? false)
                if useMatrix {
                    matrixHeads(batch, first)
                    break
                }
                if screen { screenHeads(after: pos) } else { fullHeads(after: pos) }''',
)
open(p, 'w').write(s)
