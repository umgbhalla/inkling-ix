// D-SAMPLE distribution test: one real hidden state, 20,000 seeds through all head paths.
// Runs engine head kernels directly (no engine edits); writes picks and raw logits for CPU checks.
import Foundation
import Metal

let DH = 2304, DVOCAB = 200058, DHEAD_CAP = 16384
let DHEAD_PARTS = (DVOCAB + 1023) / 1024

struct DHeadScreenArgs { var rows: UInt32; var nb: UInt32 }
struct DHeadBatchArgs { var rows: UInt32; var nb: UInt32; var stride: UInt32 }
struct DHeadReduceArgs { var rows: UInt32 }
struct DHeadCompactArgs { var rows: UInt32; var cap: UInt32; var ng: UInt32 }
struct DHeadGatherArgs { var cols: UInt32 }
struct DHeadFallbackArgs { var cols: UInt32; var cap: UInt32 }
struct DHeadPickArgs { var rows: UInt32; var cap: UInt32 }
struct DNoiseArgs { var pos: UInt32; var seed: UInt32; var invT: Float }

@main enum DistTest {
    static func die(_ s: String) -> Never { print("ERR", s); exit(1) }
    static func readIds(_ p: String) -> [Int] {
        let s = try! String(contentsOfFile: p, encoding: .utf8)
        return s.split(whereSeparator: \.isWhitespace).map { Int($0)! }
    }
    static func bytes<T>(_ v: T) -> Data { withUnsafeBytes(of: v) { Data($0) } }

    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        guard a.count == 8 else { die("dist-test MODEL PROMPT LIBRARY OUTDIR T START COUNT") }
        let model = a[1], promptPath = a[2], library = a[3], outDir = a[4]
        guard let temp = Float(a[5]), temp > 0 else { die("bad T") }
        guard let start = Int(a[6]), let count = Int(a[7]), start >= 0, count > 0 else { die("bad range") }
        let invT = Float(1.0) / temp
        guard invT.isFinite, (30 * invT).isFinite, invT != 0 else { die("bad T") }
        try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { die("no Metal") }
        let prompt = readIds(promptPath), P = prompt.count
        let engine = Engine(model: model, library: library, cap: max(P + 64, 64), chunk: KVLayout.chunk)
        guard engine.headAvailable else { die("no head table") }
        // One fixed real hidden state from the last prompt token.
        let cbP = engine.step(pos: 0, prompt: prompt[0..<P], heads: 1)
        cbP.commit(); cbP.waitUntilCompleted()
        if let e = cbP.error { die("prompt GPU: \(e)") }
        let y = engine.finalState(P - 1)
        let ybuf = device.makeBuffer(length: DH * 4, options: .storageModeShared)!
        let yd = ybuf.contents().bindMemory(to: Float.self, capacity: DH)
        for i in 0..<DH { yd[i] = y[i] }
        func pipe(_ n: String) -> MTLComputePipelineState {
            guard let p = engine.pipes[n] else { die("missing pipeline \(n)") }
            return p
        }
        let pScreen = pipe("head_screen5f_final")
        let pGather = pipe("head_gather_final")
        let pFallback = pipe("head_full_fallback_final")
        let pArgPart = pipe("argmax_part_final")
        let pPick = pipe("head_pick")
        let pReduce = pipe("head_reduce_max"), pCompact = pipe("head_compact")
        let pArgFinal = pipe("argmax_final")
        let pGreedyFallback = pipe("head_full_fallback")
        let pNorm = pipe("head_hnorm")
        let pScreenW: [Int: MTLComputePipelineState] = [
            2: pipe("head_screen_x2_final"), 3: pipe("head_screen_x3_final"),
            4: pipe("head_screen_x4_final"), 8: pipe("head_screen_x8_final")]
        let wbuf = engine.w.buffer, woff = engine.w["unembed.weight"]
        let codes = engine.headCodes, scales = engine.headScales, err = engine.headErr
        let hnormBuf = device.makeBuffer(length: 4, options: .storageModeShared)!
        let normCtrl = device.makeBuffer(length: 80, options: .storageModeShared)!
        memset(normCtrl.contents(), 0, 80)
        do {
            let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pNorm)
            e.setBuffer(ybuf, offset: 0, index: 0); e.setBuffer(hnormBuf, offset: 0, index: 1); e.setBuffer(normCtrl, offset: 0, index: 2)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let er = cb.error { die("hnorm GPU: \(er)") }
        }
        let hnorm = hnormBuf.contents().bindMemory(to: Float.self, capacity: 1)[0]
        // Raw logits from exact greedy full fallback path (same head_dot order).
        let rawLogits = device.makeBuffer(length: DVOCAB * 4, options: .storageModeShared)!
        let fbCtrl = device.makeBuffer(length: 80, options: .storageModeShared)!
        let fbP = fbCtrl.contents().bindMemory(to: UInt32.self, capacity: 20)
        for i in 0..<20 { fbP[i] = 0 }; fbP[1] = 1; fbP[2] = 1; fbP[3] = 1
        do {
            let cb = queue.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pGreedyFallback)
            e.setBuffer(wbuf, offset: woff, index: 0); e.setBuffer(ybuf, offset: 0, index: 1)
            e.setBuffer(rawLogits, offset: 0, index: 2); e.setBuffer(fbCtrl, offset: 0, index: 3)
            var args = DHeadFallbackArgs(cols: UInt32(DH), cap: UInt32(DHEAD_CAP))
            e.setBytes(&args, length: MemoryLayout<DHeadFallbackArgs>.size, index: 4)
            e.dispatchThreadgroups(MTLSize(width: DVOCAB, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let er = cb.error { die("raw logits GPU: \(er)") }
        }
        if start == 0 {
            let rawData = Data(bytes: rawLogits.contents(), count: DVOCAB * 4)
            try! rawData.write(to: URL(fileURLWithPath: outDir + "/logits.f32"))
        }
        // Shared buffers for single/full/argmax paths.
        let low = device.makeBuffer(length: DVOCAB * 4, options: .storageModeShared)!
        let high = device.makeBuffer(length: DVOCAB * 4, options: .storageModeShared)!
        let partial = device.makeBuffer(length: 128 * 4, options: .storageModeShared)!
        let ids = device.makeBuffer(length: DHEAD_CAP * 4, options: .storageModeShared)!
        let cand = device.makeBuffer(length: DHEAD_CAP * 4, options: .storageModeShared)!
        let logits = device.makeBuffer(length: DVOCAB * 4, options: .storageModeShared)!
        let ctrl = device.makeBuffer(length: 80, options: .storageModeShared)!
        let fargs = device.makeBuffer(length: 12, options: .storageModeShared)!
        let cp = ctrl.contents().bindMemory(to: UInt32.self, capacity: 20)
        for i in 0..<20 { cp[i] = 0 }; cp[1] = 1; cp[2] = 1; cp[4] = 0
        let fp = fargs.contents().bindMemory(to: UInt32.self, capacity: 3)
        fp[0] = 0; fp[1] = 1; fp[2] = 1
        let dummy = device.makeBuffer(length: 8, options: .storageModeShared)!
        // Output pick arrays for this chunk.
        let singlePosBuf = device.makeBuffer(length: count * 8 * 4, options: .storageModeShared)!
        let fallbackBuf = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        let argmaxBuf = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        var wideBufs: [Int: MTLBuffer] = [:]
        for n in [2, 3, 4, 8] { wideBufs[n] = device.makeBuffer(length: count * n * 4, options: .storageModeShared)! }
        let part = device.makeBuffer(length: 256 * 8, options: .storageModeShared)!
        let logTmp = device.makeBuffer(length: 4, options: .storageModeShared)!

        func setNoise(_ e: MTLComputeCommandEncoder, _ idx: Int, _ pos: UInt32, _ seed: UInt32) {
            var n = DNoiseArgs(pos: pos, seed: seed, invT: invT)
            e.setBytes(&n, length: MemoryLayout<DNoiseArgs>.size, index: idx)
        }
        func screenArgs(_ e: MTLComputeCommandEncoder) {
            var a = DHeadScreenArgs(rows: UInt32(DVOCAB), nb: 72)
            e.setBytes(&a, length: MemoryLayout<DHeadScreenArgs>.size, index: 7)
        }
        func reduceCompact(_ e: MTLComputeCommandEncoder, lowBuf: MTLBuffer, lowOff: Int,
                           highBuf: MTLBuffer, highOff: Int) {
            e.setComputePipelineState(pReduce)
            e.setBuffer(lowBuf, offset: lowOff, index: 0); e.setBuffer(partial, offset: 0, index: 1)
            e.setBuffer(ctrl, offset: 0, index: 2); e.setBuffer(fargs, offset: 0, index: 3)
            var ra = DHeadReduceArgs(rows: UInt32(DVOCAB))
            e.setBytes(&ra, length: MemoryLayout<DHeadReduceArgs>.size, index: 4)
            e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
            e.setComputePipelineState(pCompact)
            e.setBuffer(highBuf, offset: highOff, index: 0); e.setBuffer(partial, offset: 0, index: 1)
            e.setBuffer(ids, offset: 0, index: 2); e.setBuffer(ctrl, offset: 0, index: 3)
            e.setBuffer(lowBuf, offset: lowOff, index: 4); e.setBuffer(fargs, offset: 0, index: 5)
            var ca = DHeadCompactArgs(rows: UInt32(DVOCAB), cap: UInt32(DHEAD_CAP), ng: 128)
            e.setBytes(&ca, length: MemoryLayout<DHeadCompactArgs>.size, index: 6)
            e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
        }
        func gatherFallbackPick(_ e: MTLComputeCommandEncoder, yBuf: MTLBuffer, yOff: Int,
                                pos: UInt32, seed: UInt32, tokenBuf: MTLBuffer, tokenOff: Int) {
            e.setComputePipelineState(pGather)
            e.setBuffer(wbuf, offset: woff, index: 0); e.setBuffer(yBuf, offset: yOff, index: 1)
            e.setBuffer(ids, offset: 0, index: 2); e.setBuffer(ctrl, offset: 0, index: 3)
            e.setBuffer(cand, offset: 0, index: 4)
            var ga = DHeadGatherArgs(cols: UInt32(DH))
            e.setBytes(&ga, length: MemoryLayout<DHeadGatherArgs>.size, index: 5)
            setNoise(e, 6, pos, seed)
            e.dispatchThreadgroups(indirectBuffer: ctrl, indirectBufferOffset: 0,
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
            e.setComputePipelineState(pFallback)
            e.setBuffer(wbuf, offset: woff, index: 0); e.setBuffer(yBuf, offset: yOff, index: 1)
            e.setBuffer(logits, offset: 0, index: 2); e.setBuffer(ctrl, offset: 0, index: 3)
            var fa = DHeadFallbackArgs(cols: UInt32(DH), cap: UInt32(DHEAD_CAP))
            e.setBytes(&fa, length: MemoryLayout<DHeadFallbackArgs>.size, index: 4)
            setNoise(e, 5, pos, seed)
            e.dispatchThreadgroups(indirectBuffer: fargs, indirectBufferOffset: 0,
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
            e.setComputePipelineState(pPick)
            e.setBuffer(cand, offset: 0, index: 0); e.setBuffer(ids, offset: 0, index: 1)
            e.setBuffer(logits, offset: 0, index: 2); e.setBuffer(ctrl, offset: 0, index: 3)
            e.setBuffer(tokenBuf, offset: tokenOff, index: 4); e.setBuffer(dummy, offset: 0, index: 5)
            var pa = DHeadPickArgs(rows: UInt32(DVOCAB), cap: UInt32(DHEAD_CAP))
            e.setBytes(&pa, length: MemoryLayout<DHeadPickArgs>.size, index: 6)
            e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
        }
        func singleScreen(_ e: MTLComputeCommandEncoder, seed: UInt32, pos: UInt32,
                          tokenBuf: MTLBuffer, tokenOff: Int) {
            e.setComputePipelineState(pScreen)
            e.setBuffer(codes, offset: 0, index: 0); e.setBuffer(scales, offset: 0, index: 1)
            e.setBuffer(err, offset: 0, index: 2); e.setBuffer(ybuf, offset: 0, index: 3)
            e.setBuffer(hnormBuf, offset: 0, index: 4); e.setBuffer(low, offset: 0, index: 5); e.setBuffer(high, offset: 0, index: 6)
            screenArgs(e); setNoise(e, 8, pos, seed)
            e.dispatchThreadgroups(MTLSize(width: DVOCAB, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            e.memoryBarrier(scope: .buffers)
            reduceCompact(e, lowBuf: low, lowOff: 0, highBuf: high, highOff: 0)
            gatherFallbackPick(e, yBuf: ybuf, yOff: 0, pos: pos, seed: seed, tokenBuf: tokenBuf, tokenOff: tokenOff)
        }
        // Wide buffers (max N=8) reused per seed.
        let yWide = device.makeBuffer(length: 8 * DH * 4, options: .storageModeShared)!
        let ywd = yWide.contents().bindMemory(to: Float.self, capacity: 8 * DH)
        for t in 0..<8 { for i in 0..<DH { ywd[t * DH + i] = yd[i] } }
        let hWide = device.makeBuffer(length: 8 * 4, options: .storageModeShared)!
        let hwd = hWide.contents().bindMemory(to: Float.self, capacity: 8)
        for t in 0..<8 { hwd[t] = hnorm }
        let lowWide = device.makeBuffer(length: 8 * DVOCAB * 4, options: .storageModeShared)!
        let highWide = device.makeBuffer(length: 8 * DVOCAB * 4, options: .storageModeShared)!
        // Full fallback path buffers.
        let fbLogits = device.makeBuffer(length: DVOCAB * 4, options: .storageModeShared)!
        let fbC = device.makeBuffer(length: 80, options: .storageModeShared)!
        let fbCp = fbC.contents().bindMemory(to: UInt32.self, capacity: 20)
        for i in 0..<20 { fbCp[i] = 0 }; fbCp[1] = 1; fbCp[2] = 1; fbCp[3] = 1

        let batch = 64
        var s0 = 0
        while s0 < count {
            let n = min(batch, count - s0)
            let cb = queue.makeCommandBuffer()!
            let e = cb.makeComputeCommandEncoder()!
            for j in 0..<n {
                let idx = s0 + j
                let seed = UInt32(start + idx)
                // single screen at positions 0..7 (pos0 = distribution; pos t = wide slot reference)
                for t in 0..<8 {
                    singleScreen(e, seed: seed, pos: UInt32(t), tokenBuf: singlePosBuf, tokenOff: (idx * 8 + t) * 4)
                }
                // full fallback path at pos 0
                e.setComputePipelineState(pFallback)
                e.setBuffer(wbuf, offset: woff, index: 0); e.setBuffer(ybuf, offset: 0, index: 1)
                e.setBuffer(fbLogits, offset: 0, index: 2); e.setBuffer(fbC, offset: 0, index: 3)
                var fa = DHeadFallbackArgs(cols: UInt32(DH), cap: UInt32(DHEAD_CAP))
                e.setBytes(&fa, length: MemoryLayout<DHeadFallbackArgs>.size, index: 4)
                setNoise(e, 5, 0, seed)
                e.dispatchThreadgroups(MTLSize(width: DVOCAB, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(pPick)
                e.setBuffer(cand, offset: 0, index: 0); e.setBuffer(ids, offset: 0, index: 1)
                e.setBuffer(fbLogits, offset: 0, index: 2); e.setBuffer(fbC, offset: 0, index: 3)
                e.setBuffer(fallbackBuf, offset: idx * 4, index: 4); e.setBuffer(dummy, offset: 0, index: 5)
                var pa = DHeadPickArgs(rows: UInt32(DVOCAB), cap: UInt32(DHEAD_CAP))
                e.setBytes(&pa, length: MemoryLayout<DHeadPickArgs>.size, index: 6)
                e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                // argmax_part_final path at pos 0
                e.setComputePipelineState(pArgPart)
                e.setBuffer(rawLogits, offset: 0, index: 0); e.setBuffer(part, offset: 0, index: 1)
                var nn = UInt32(DVOCAB)
                e.setBytes(&nn, length: 4, index: 2)
                setNoise(e, 3, 0, seed)
                e.dispatchThreadgroups(MTLSize(width: DHEAD_PARTS, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                e.setComputePipelineState(pArgFinal)
                e.setBuffer(part, offset: 0, index: 0); e.setBuffer(argmaxBuf, offset: idx * 4, index: 1)
                e.setBuffer(logTmp, offset: 0, index: 2)
                var af = SIMD2<UInt32>(UInt32(DHEAD_PARTS), 0)
                e.setBytes(&af, length: 8, index: 3)
                e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.memoryBarrier(scope: .buffers)
                // wide screens N=2,3,4,8 with token in every slot
                for N in [2, 3, 4, 8] {
                    e.setComputePipelineState(pScreenW[N]!)
                    e.setBuffer(codes, offset: 0, index: 0); e.setBuffer(scales, offset: 0, index: 1)
                    e.setBuffer(err, offset: 0, index: 2); e.setBuffer(yWide, offset: 0, index: 3)
                    e.setBuffer(hWide, offset: 0, index: 4); e.setBuffer(lowWide, offset: 0, index: 5)
                    e.setBuffer(highWide, offset: 0, index: 6)
                    var ba = DHeadBatchArgs(rows: UInt32(DVOCAB), nb: 72, stride: UInt32(DH))
                    e.setBytes(&ba, length: MemoryLayout<DHeadBatchArgs>.size, index: 7)
                    setNoise(e, 8, 0, seed)
                    e.dispatchThreadgroups(MTLSize(width: DVOCAB, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e.memoryBarrier(scope: .buffers)
                    let wb = wideBufs[N]!
                    for t in 0..<N {
                        reduceCompact(e, lowBuf: lowWide, lowOff: t * DVOCAB * 4,
                                      highBuf: highWide, highOff: t * DVOCAB * 4)
                        gatherFallbackPick(e, yBuf: yWide, yOff: t * DH * 4, pos: UInt32(t), seed: seed,
                                           tokenBuf: wb, tokenOff: (idx * N + t) * 4)
                    }
                }
            }
            e.endEncoding()
            cb.commit(); cb.waitUntilCompleted()
            if let er = cb.error { die("batch GPU: \(er)") }
            s0 += n
        }
        let tag = "T\(String(format: "%g", temp))_\(start)_\(count)"
        try! Data(bytes: singlePosBuf.contents(), count: count * 8 * 4).write(to: URL(fileURLWithPath: "\(outDir)/singlepos_\(tag).bin"))
        try! Data(bytes: fallbackBuf.contents(), count: count * 4).write(to: URL(fileURLWithPath: "\(outDir)/fallback_\(tag).bin"))
        try! Data(bytes: argmaxBuf.contents(), count: count * 4).write(to: URL(fileURLWithPath: "\(outDir)/argmax_\(tag).bin"))
        for N in [2, 3, 4, 8] {
            try! Data(bytes: wideBufs[N]!.contents(), count: count * N * 4).write(to: URL(fileURLWithPath: "\(outDir)/wide\(N)_\(tag).bin"))
        }
        print("DONE T=\(temp) start=\(start) count=\(count)")
    }
}
