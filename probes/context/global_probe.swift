// Isolated probe for global one-token attention split into 4096-position blocks.
//   global_probe LIBRARY verify POS...
//   global_probe LIBRARY time POS...
// Compares global_split_block + global_split_join against attention_all byte for byte,
// and times both for one global visit (K/V for one KV head group of 3 query heads).
import Foundation
import Metal

func fail(_ message: String, status: Int32 = 2) -> Never { print(message); exit(status) }

let H = 2304, PAST = 32, BLOCK = 4096

@inline(__always) func bf16Bits(_ x: Float) -> UInt16 {
    let u = x.bitPattern
    return UInt16(truncatingIfNeeded: (u &+ 0x7FFF &+ ((u >> 16) & 1)) >> 16)
}

struct RNG {
    var s: UInt64
    mutating func next() -> UInt64 {
        s &+= 0x9E3779B97F4A7C15
        var z = s
        z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
        z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
        return z ^ (z >> 31)
    }
    mutating func unit() -> Float { Float(next() >> 40) / Float(1 << 24) }
    mutating func sym() -> Float { unit() * 2 - 1 }
}

final class Inputs {
    let kraw: [Float], vraw: [Float], khist: [Float], vhist: [Float]
    let kw: [UInt16], vw: [UInt16], ktap: [Float], vtap: [Float]
    let qraw: [Float], rel: [Float], qscale: [UInt16], rscale: [UInt16]
    let proj: [UInt16], sink: [Float], gate: [Float]
    let K: [UInt16], V: [UInt16]

    init(seed: UInt64, cap: Int, randomKV: Bool) {
        var r = RNG(s: seed)
        func floats(_ n: Int, _ amp: Float = 1) -> [Float] { (0..<n).map { _ in r.sym() * amp } }
        func bf16s(_ n: Int, _ lo: Float = -1, _ hi: Float = 1) -> [UInt16] {
            (0..<n).map { _ in bf16Bits(lo + (hi - lo) * r.unit()) }
        }
        kraw = floats(1024, 0.5); vraw = floats(1024, 0.5)
        khist = (0..<(PAST * H)).map { _ in r.sym() }
        vhist = (0..<(PAST * H)).map { _ in r.sym() }
        kw = bf16s(4096, -0.5, 0.5); vw = bf16s(4096, -0.5, 0.5)
        ktap = floats(32, 0.2); vtap = floats(32, 0.2)
        qraw = floats(3072, 1); rel = floats(384, 1)
        qscale = bf16s(3072, 0.5, 1.5); rscale = bf16s(384, 0.5, 1.5)
        proj = bf16s(16 * 1024, -0.5, 0.5)
        sink = floats(24, 1); gate = floats(3072, 1)
        if randomKV {
            let n = cap * 1024
            K = (0..<n).map { _ in bf16Bits(r.sym() * 1.25) }
            V = (0..<n).map { _ in bf16Bits(r.sym() * 1.25) }
        } else {
            K = []; V = []
        }
    }
}

func makeBuf<T>(_ device: MTLDevice, _ values: [T]) -> MTLBuffer {
    let length = max(1, values.count * MemoryLayout<T>.stride)
    let b = device.makeBuffer(length: length, options: .storageModeShared)!
    values.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, $0.count) }
    return b
}
func makeRaw(_ device: MTLDevice, bytes: Int) -> MTLBuffer {
    device.makeBuffer(length: max(1, bytes), options: .storageModeShared)!
}
func zero(_ b: MTLBuffer) { memset(b.contents(), 0, b.length) }
func fillU16(_ b: MTLBuffer, _ v: UInt16) {
    let n = b.length / 2
    b.contents().bindMemory(to: UInt16.self, capacity: n).initialize(repeating: v, count: n)
}

final class Set {
    let kraw, vraw, khist, vhist, kw, vw, ktap, vtap, K, V: MTLBuffer
    let qraw, rel, qscale, rscale, proj, sink, gate: MTLBuffer
    let out, qout, scoreOut, ptop, pz, pacc: MTLBuffer

    init(device: MTLDevice, input: Inputs, cap: Int, maxBlocks: Int, fillKV: UInt16?) {
        kraw = makeBuf(device, input.kraw); vraw = makeBuf(device, input.vraw)
        khist = makeBuf(device, input.khist); vhist = makeBuf(device, input.vhist)
        kw = makeBuf(device, input.kw); vw = makeBuf(device, input.vw)
        ktap = makeBuf(device, input.ktap); vtap = makeBuf(device, input.vtap)
        if let fillKV {
            K = makeRaw(device, bytes: cap * 1024 * 2); V = makeRaw(device, bytes: cap * 1024 * 2)
            fillU16(K, fillKV); fillU16(V, fillKV)
        } else {
            K = makeBuf(device, input.K); V = makeBuf(device, input.V)
        }
        qraw = makeBuf(device, input.qraw); rel = makeBuf(device, input.rel)
        qscale = makeBuf(device, input.qscale); rscale = makeBuf(device, input.rscale)
        proj = makeBuf(device, input.proj); sink = makeBuf(device, input.sink); gate = makeBuf(device, input.gate)
        out = makeRaw(device, bytes: 3072 * 4); zero(out)
        qout = makeRaw(device, bytes: 3072 * 4); zero(qout)
        scoreOut = makeRaw(device, bytes: 24 * cap * 4); zero(scoreOut)
        ptop = makeRaw(device, bytes: 24 * maxBlocks * 4); zero(ptop)
        pz = makeRaw(device, bytes: 24 * maxBlocks * 4); zero(pz)
        pacc = makeRaw(device, bytes: 24 * maxBlocks * 32 * 16); zero(pacc)
    }
}

func wordsBytes(_ words: [UInt32]) -> [UInt8] {
    words.withUnsafeBytes { Array($0) }
}

func encodeAttentionAll(_ enc: MTLComputeCommandEncoder, _ pipe: MTLComputePipelineState,
                        _ s: Set, pos: Int, cap: Int, tau: Float) {
    enc.setComputePipelineState(pipe)
    let bufs: [MTLBuffer] = [s.kraw, s.vraw, s.khist, s.vhist, s.kw, s.vw, s.ktap, s.vtap, s.K, s.V,
                             s.qraw, s.rel, s.qscale, s.rscale, s.proj, s.sink, s.gate, s.out, s.qout, s.scoreOut]
    for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    let bytes = wordsBytes([UInt32(pos), 0, UInt32(cap), 1, tau.bitPattern])
    bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: 20, index: 20) }
    enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}

func encodeSplit(_ enc: MTLComputeCommandEncoder, _ blockPipe: MTLComputePipelineState,
                 _ joinPipe: MTLComputePipelineState, _ s: Set, pos: Int, cap: Int, tau: Float) {
    let blocks = pos / BLOCK + 1
    enc.setComputePipelineState(blockPipe)
    let bufs: [MTLBuffer] = [s.kraw, s.vraw, s.khist, s.vhist, s.kw, s.vw, s.ktap, s.vtap, s.K, s.V,
                             s.qraw, s.rel, s.qscale, s.rscale, s.proj, s.sink, s.gate, s.out, s.qout, s.scoreOut,
                             s.ptop, s.pz, s.pacc]
    for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    let bytes = wordsBytes([UInt32(pos), UInt32(cap), UInt32(blocks), tau.bitPattern])
    bytes.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: 16, index: 23) }
    enc.dispatchThreadgroups(MTLSize(width: 8 * blocks, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.memoryBarrier(scope: .buffers)
    enc.setComputePipelineState(joinPipe)
    let joinBufs: [MTLBuffer] = [s.ptop, s.pz, s.pacc, s.sink, s.gate, s.out]
    for (i, b) in joinBufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    var bl = UInt32(blocks)
    withUnsafeBytes(of: &bl) { enc.setBytes($0.baseAddress!, length: 4, index: 6) }
    enc.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}

func newEncoder(_ cb: MTLCommandBuffer) -> MTLComputeCommandEncoder {
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    return cb.makeComputeCommandEncoder(descriptor: pass)!
}

func compareU32(_ name: String, _ a: MTLBuffer, _ b: MTLBuffer, count: Int) -> String? {
    let pa = a.contents().bindMemory(to: UInt32.self, capacity: count)
    let pb = b.contents().bindMemory(to: UInt32.self, capacity: count)
    for i in 0..<count where pa[i] != pb[i] {
        return "\(name)[\(i)] \(String(pa[i], radix: 16)) vs \(String(pb[i], radix: 16))"
    }
    return nil
}
func compareU16(_ name: String, _ a: MTLBuffer, _ b: MTLBuffer, count: Int) -> String? {
    let pa = a.contents().bindMemory(to: UInt16.self, capacity: count)
    let pb = b.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count where pa[i] != pb[i] { return "\(name)[\(i)] \(pa[i]) vs \(pb[i])" }
    return nil
}

let args = CommandLine.arguments
if args.count < 4 { fail("usage: global_probe LIBRARY verify|time POS...") }
setbuf(stdout, nil)
let libraryPath = args[1], mode = args[2]
let positions = args.dropFirst(3).map { Int($0)! }
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { fail("no Metal device") }
print("device \(device.name), maxThreadgroupMemoryLength \(device.maxThreadgroupMemoryLength)")
let library = try! device.makeLibrary(URL: URL(fileURLWithPath: libraryPath))
guard let fnAll = library.makeFunction(name: "attention_all"),
      let fnBlock = library.makeFunction(name: "global_split_block"),
      let fnJoin = library.makeFunction(name: "global_split_join") else { fail("missing kernel functions") }
let pipeAll = try! device.makeComputePipelineState(function: fnAll)
let pipeBlock = try! device.makeComputePipelineState(function: fnBlock)
let pipeJoin = try! device.makeComputePipelineState(function: fnJoin)
print("pipelines ready: all \(pipeAll.maxTotalThreadsPerThreadgroup), block \(pipeBlock.maxTotalThreadsPerThreadgroup), join \(pipeJoin.maxTotalThreadsPerThreadgroup)")
let maxPos = positions.max()!, cap = maxPos + 64
let maxBlocks = maxPos / BLOCK + 1

if mode == "verify" {
    print("building inputs cap \(cap)")
    let input = Inputs(seed: 0x1234_5678_9ABC_DEF0, cap: cap, randomKV: true)
    print("inputs ready; creating sets")
    let sAll = Set(device: device, input: input, cap: cap, maxBlocks: maxBlocks, fillKV: nil)
    let sSplit = Set(device: device, input: input, cap: cap, maxBlocks: maxBlocks, fillKV: nil)
    print("sets ready")
    var bad = 0
    for pos in positions {
        let tau: Float = 1 + 0.1 * log(max(Float(pos + 1) / 8192, 1))
        print("pos \(pos): attention_all start")
        do {
            let cb = queue.makeCommandBuffer()!
            let enc = newEncoder(cb)
            encodeAttentionAll(enc, pipeAll, sAll, pos: pos, cap: cap, tau: tau)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let e = cb.error { fail("attention_all GPU error: \(e)", status: 1) }
        }
        print("pos \(pos): split start")
        do {
            let cb = queue.makeCommandBuffer()!
            let enc = newEncoder(cb)
            encodeSplit(enc, pipeBlock, pipeJoin, sSplit, pos: pos, cap: cap, tau: tau)
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let e = cb.error { fail("split GPU error: \(e)", status: 1) }
        }
        print("pos \(pos): compare")
        var diffs: [String] = []
        if let d = compareU32("out", sAll.out, sSplit.out, count: 3072) { diffs.append(d) }
        if let d = compareU32("qout", sAll.qout, sSplit.qout, count: 3072) { diffs.append(d) }
        if let d = compareU32("scoreOut", sAll.scoreOut, sSplit.scoreOut, count: 24 * cap) { diffs.append(d) }
        if let d = compareU16("K", sAll.K, sSplit.K, count: cap * 1024) { diffs.append(d) }
        if let d = compareU16("V", sAll.V, sSplit.V, count: cap * 1024) { diffs.append(d) }
        if let d = compareU32("khist", sAll.khist, sSplit.khist, count: PAST * H) { diffs.append(d) }
        if let d = compareU32("vhist", sAll.vhist, sSplit.vhist, count: PAST * H) { diffs.append(d) }
        if diffs.isEmpty {
            print("pos \(pos): PASS (blocks \(pos / BLOCK + 1))")
        } else {
            bad += 1
            print("pos \(pos): FAIL (blocks \(pos / BLOCK + 1)): \(diffs.prefix(3).joined(separator: "; "))")
        }
    }
    if bad > 0 { exit(1) }
} else if mode == "time" {
    let input = Inputs(seed: 0x1234_5678_9ABC_DEF0, cap: cap, randomKV: false)
    let s = Set(device: device, input: input, cap: cap, maxBlocks: maxBlocks, fillKV: bf16Bits(0.25))
    func measure(_ encode: (MTLComputeCommandEncoder) -> Void, iterations: Int) -> Double {
        // one warm-up command buffer
        do {
            let cb = queue.makeCommandBuffer()!
            let enc = newEncoder(cb)
            encode(enc); enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let e = cb.error { fail("warmup GPU error: \(e)", status: 1) }
        }
        var samples: [Double] = []
        for _ in 0..<3 {
            let cb = queue.makeCommandBuffer()!
            let enc = newEncoder(cb)
            for i in 0..<iterations {
                if i > 0 { enc.memoryBarrier(scope: .buffers) }
                encode(enc)
            }
            enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
            if let e = cb.error { fail("timed GPU error: \(e)", status: 1) }
            samples.append((cb.gpuEndTime - cb.gpuStartTime) * 1e3 / Double(iterations))
        }
        samples.sort()
        return samples[1]
    }
    for pos in positions {
        let tau: Float = 1 + 0.1 * log(max(Float(pos + 1) / 8192, 1))
        let est = max(0.05, 5.5e-5 * Double(pos + 1))
        let iterations = max(4, min(64, Int(30.0 / est)))
        let blocks = pos / BLOCK + 1
        let bytes = 8 * (pos + 1) * 512  // unique K+V bytes per global visit
        let all = measure({ enc in encodeAttentionAll(enc, pipeAll, s, pos: pos, cap: cap, tau: tau) }, iterations: iterations)
        let split = measure({ enc in encodeSplit(enc, pipeBlock, pipeJoin, s, pos: pos, cap: cap, tau: tau) }, iterations: iterations)
        print(String(format: "pos %6d: blocks %2d, attention_all %.3f ms (%.0f GB/s), split %.3f ms (%.0f GB/s), speedup %.2fx, 8 visits %.2f -> %.2f ms (save %.2f ms)",
                     pos, blocks, all, Double(bytes) / (all * 1e6), split, Double(bytes) / (split * 1e6),
                     all / split, all * 8, split * 8, (all - split) * 8))
    }
} else {
    fail("unknown mode \(mode)")
}
