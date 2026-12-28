import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 3 || args.count > 5 {
    print("usage: grid_barrier_probe <grid_barrier_probe.metallib> <warm_load.metallib> [rounds=6] [spin_limit=10000]")
    exit(2)
}
let libPath = args[1]
let warmPath = args[2]
let rounds = args.count > 3 ? Int(args[3])! : 6
let spinLimit = args.count > 4 ? UInt32(args[4])! : 10_000
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let G = 40, TPG = 32, H = 2304

struct GridArgs { var n: UInt32; var spin_limit: UInt32 }
struct StageArgs { var stage: UInt32 }
precondition(MemoryLayout<GridArgs>.size == 8 && MemoryLayout<StageArgs>.size == 4)

func library(_ path: String) -> MTLLibrary {
    try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
}
func pipe(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let lib = library(libPath)
let warmLib = library(warmPath)
let pPersistEmpty = pipe(lib, "persistent_empty")
let pPersistReal = pipe(lib, "persistent_real")
let pStageEmpty = pipe(lib, "stage_empty")
let pStageReal = pipe(lib, "stage_real")
let pWarm = pipe(warmLib, "warm_load")

let warmIn = dev.makeBuffer(length: 64 * 1024 * 1024, options: .storageModeShared)!
let warmOut = dev.makeBuffer(length: 1152 * 32 * 4, options: .storageModeShared)!
do {
    let p = warmIn.contents().bindMemory(to: SIMD4<Float>.self, capacity: 64 * 1024 * 1024 / 16)
    for i in 0..<(64 * 1024 * 1024 / 16) {
        let f = Float(i % 1024) * 0.001
        p[i] = SIMD4<Float>(f, f + 0.1, f + 0.2, f + 0.3)
    }
}

func warmOnce(reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    e.setComputePipelineState(pWarm)
    e.setBuffer(warmIn, offset: 0, index: 0)
    e.setBuffer(warmOut, offset: 0, index: 1)
    for _ in 0..<reps {
        e.dispatchThreadgroups(MTLSize(width: 1152, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}

// Calibrate the warm-up reps once so each warm command buffer is about 30 ms.
var warmReps = 1
do {
    let cal = warmOnce(reps: 10)
    let per = max(cal / 10.0, 0.001)
    warmReps = max(1, min(300, Int((30.0 / per).rounded())))
    for _ in 0..<4 {
        let ms = warmOnce(reps: warmReps)
        if ms > 45.0 { warmReps = max(1, Int(Double(warmReps) * 30.0 / ms)); continue }
        if ms < 20.0 { warmReps = min(300, Int(ceil(Double(warmReps) * 30.0 / ms))); continue }
        break
    }
}
print("WARM_CAL reps=\(warmReps) spin_limit=\(spinLimit) rounds=\(rounds)")

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted(); let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

func expectedHistory(kind: String, n: Int) -> [Float] {
    if kind == "empty" {
        var cur = (0..<G).map { Float($0) }
        var out = [Float](repeating: 0, count: n * G)
        for s in 0..<n {
            var nxt = [Float](repeating: 0, count: G)
            for g in 0..<G { nxt[g] = cur[(g + 1) % G] + 1.0 }
            for g in 0..<G { out[s * G + g] = nxt[g] }
            cur = nxt
        }
        return out
    }
    var cur = (0..<H).map { Float(($0 % 17) - 8) }
    var out = [Float](repeating: 0, count: n * H)
    for s in 0..<n {
        var nxt = [Float](repeating: 0, count: H)
        for c in 0..<H {
            var v: Float = 0
            v += cur[c]
            v += 1.0
            for _ in 0..<6 { v += 0.0 }
            nxt[c] = v
            out[s * H + c] = v
        }
        cur = nxt
    }
    return out
}

func mismatch(_ hist: MTLBuffer, expected: [Float]) -> (Int, Int) {
    let p = hist.contents().bindMemory(to: Float.self, capacity: expected.count)
    var bad = 0, first = -1
    for i in 0..<expected.count where p[i].bitPattern != expected[i].bitPattern {
        bad += 1
        if first < 0 { first = i }
    }
    return (bad, first)
}

func makeBufferFloats(_ count: Int) -> MTLBuffer {
    dev.makeBuffer(length: count * 4, options: .storageModeShared)!
}
func fillFloats(_ b: MTLBuffer, _ vals: [Float]) {
    let p = b.contents().bindMemory(to: Float.self, capacity: vals.count)
    for i in 0..<vals.count { p[i] = vals[i] }
}

struct RunResult {
    let gpuMs: Double
    let stale: Int
    let firstBad: Int
    let entered: Int
    let passed: Int
    let timeouts: Int
    let failed: Int
}

func runPersistent(kind: String, n: Int) -> RunResult {
    let len = kind == "empty" ? G : H
    let histCount = n * len
    let A = makeBufferFloats(H)
    let B = makeBufferFloats(H)
    let hist = makeBufferFloats(histCount)
    let fixed = makeBufferFloats(7 * H)
    let state = dev.makeBuffer(length: 32, options: .storageModeShared)!
    memset(state.contents(), 0, 32)
    memset(hist.contents(), 0, hist.length)
    if kind == "empty" {
        fillFloats(A, (0..<G).map { Float($0) })
        fillFloats(B, [Float](repeating: 0, count: G))
    } else {
        fillFloats(A, (0..<H).map { Float(($0 % 17) - 8) })
        fillFloats(B, [Float](repeating: 0, count: H))
        var fix = [Float](repeating: 0, count: 7 * H)
        for c in 0..<H { fix[c] = 1.0 }
        fillFloats(fixed, fix)
    }
    let expected = expectedHistory(kind: kind, n: n)
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    var a = GridArgs(n: UInt32(n), spin_limit: spinLimit)
    if kind == "empty" {
        e.setComputePipelineState(pPersistEmpty)
        e.setBuffer(A, offset: 0, index: 0); e.setBuffer(B, offset: 0, index: 1)
        e.setBuffer(hist, offset: 0, index: 2); e.setBuffer(state, offset: 0, index: 3)
        e.setBytes(&a, length: MemoryLayout<GridArgs>.size, index: 4)
    } else {
        e.setComputePipelineState(pPersistReal)
        e.setBuffer(A, offset: 0, index: 0); e.setBuffer(B, offset: 0, index: 1)
        e.setBuffer(hist, offset: 0, index: 2); e.setBuffer(state, offset: 0, index: 3)
        e.setBuffer(fixed, offset: 0, index: 4)
        e.setBytes(&a, length: MemoryLayout<GridArgs>.size, index: 5)
    }
    e.dispatchThreadgroups(MTLSize(width: G, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    let (bad, first) = mismatch(hist, expected: expected)
    let st = state.contents().bindMemory(to: UInt32.self, capacity: 8)
    return RunResult(gpuMs: ms, stale: bad, firstBad: first, entered: Int(st[5]),
                     passed: Int(st[3]), timeouts: Int(st[4]), failed: Int(st[2]))
}

func runSeparate(kind: String, n: Int) -> RunResult {
    let len = kind == "empty" ? G : H
    let histCount = n * len
    let A = makeBufferFloats(H)
    let B = makeBufferFloats(H)
    let hist = makeBufferFloats(histCount)
    let fixed = makeBufferFloats(7 * H)
    memset(hist.contents(), 0, hist.length)
    if kind == "empty" {
        fillFloats(A, (0..<G).map { Float($0) })
        fillFloats(B, [Float](repeating: 0, count: G))
    } else {
        fillFloats(A, (0..<H).map { Float(($0 % 17) - 8) })
        fillFloats(B, [Float](repeating: 0, count: H))
        var fix = [Float](repeating: 0, count: 7 * H)
        for c in 0..<H { fix[c] = 1.0 }
        fillFloats(fixed, fix)
    }
    let expected = expectedHistory(kind: kind, n: n)
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    for s in 0..<n {
        let inBuf = (s & 1) == 0 ? A : B
        let outBuf = (s & 1) == 0 ? B : A
        var sa = StageArgs(stage: UInt32(s))
        if kind == "empty" {
            e.setComputePipelineState(pStageEmpty)
            e.setBuffer(inBuf, offset: 0, index: 0); e.setBuffer(outBuf, offset: 0, index: 1)
            e.setBuffer(hist, offset: 0, index: 2)
            e.setBytes(&sa, length: MemoryLayout<StageArgs>.size, index: 3)
        } else {
            e.setComputePipelineState(pStageReal)
            e.setBuffer(inBuf, offset: 0, index: 0); e.setBuffer(outBuf, offset: 0, index: 1)
            e.setBuffer(hist, offset: 0, index: 2); e.setBuffer(fixed, offset: 0, index: 3)
            e.setBytes(&sa, length: MemoryLayout<StageArgs>.size, index: 4)
        }
        e.dispatchThreadgroups(MTLSize(width: G, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: TPG, height: 1, depth: 1))
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    let (bad, first) = mismatch(hist, expected: expected)
    return RunResult(gpuMs: ms, stale: bad, firstBad: first, entered: 0,
                     passed: 0, timeouts: 0, failed: 0)
}

for n in [2, 20, 200] {
    for kind in ["empty", "real"] {
        var resP: [RunResult] = [], resS: [RunResult] = []
        var warmTimes: [Double] = []
        for round in 0..<rounds {
            let wms = warmOnce(reps: warmReps)
            if wms > 50.0 { print("GPU_LIMIT_EXCEEDED warm \(wms) ms"); exit(1) }
            warmTimes.append(wms)
            let order = round % 2 == 0 ? ["persistent", "separate"] : ["separate", "persistent"]
            for impl in order {
                let r = impl == "persistent" ? runPersistent(kind: kind, n: n) : runSeparate(kind: kind, n: n)
                if r.gpuMs > 50.0 { print("GPU_LIMIT_EXCEEDED \(r.gpuMs) ms"); exit(1) }
                if impl == "persistent" { resP.append(r) } else { resS.append(r) }
                let barriers = n - 1
                let alive = impl == "persistent" ? "\(r.passed)/\(barriers)" : "n/a"
                print(String(format: "CASE %@ n=%d round=%d impl=%@ gpu_ms=%.4f us_per_stage=%.3f warm_ms=%.2f stale=%d first_bad=%d failed=%d timeouts=%d entered=%d all40=%@",
                             kind, n, round, impl, r.gpuMs, r.gpuMs * 1000.0 / Double(n), wms,
                             r.stale, r.firstBad, r.failed, r.timeouts, r.entered, alive))
                if r.stale > 0 || r.failed > 0 || r.timeouts > 0 { print("SAFETY_FAIL kind=\(kind) n=\(n) impl=\(impl)"); exit(1) }
            }
        }
        let pTimes = resP.map { $0.gpuMs * 1000.0 / Double(n) }
        let sTimes = resS.map { $0.gpuMs * 1000.0 / Double(n) }
        let pAll = resP.reduce(0) { $0 + $1.passed }, sAll = resS.reduce(0) { $0 + $1.passed }
        print(String(format: "SUMMARY kind=%@ n=%d persistent_us=%.3f separate_us=%.3f delta_us=%.3f warm_median_ms=%.2f warm_min=%.2f warm_max=%.2f all40_persistent=%d/%d",
                     kind, n, median(pTimes), median(sTimes), median(sTimes) - median(pTimes),
                     median(warmTimes), warmTimes.min()!, warmTimes.max()!, pAll, (n - 1) * rounds))
    }
}
