import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 2 || args.count > 3 {
    print("usage: engine_like_probe <attn_res_split.metallib> [gap|floor|all]")
    exit(2)
}
let libPath = args[1]
let mode = args.count > 2 ? args[2] : "all"
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let H = 2304

struct ResArgs {
    var nsrc: UInt32
    var nq: UInt32
    var add: Int32
    var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
}
precondition(MemoryLayout<ResArgs>.size == 36)

func makeFloat(_ n: Int, phase: Float) -> MTLBuffer {
    let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
    let p = b.contents().bindMemory(to: Float.self, capacity: n)
    for i in 0..<n {
        let f = Float(i)
        p[i] = 0.8 * sinf(f * 0.0137 + phase) + 0.2 * cosf(f * 0.0071 - phase)
    }
    return b
}
func bfBits(_ x: Float) -> UInt16 {
    let u = x.bitPattern
    return UInt16((u &+ 0x7FFF + ((u >> 16) & 1)) >> 16)
}
func makeBF16(_ n: Int) -> MTLBuffer {
    let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
    let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
    for i in 0..<n { p[i] = bfBits(0.5 + 0.45 * sinf(Float(i) * 0.011 + 0.3)) }
    return b
}
func median(_ xs: [Double]) -> Double {
    let s = xs.sorted(); let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

let R = makeFloat(16 * H, phase: 0.2)
let Q = makeFloat(3 * H, phase: 1.1)
let w = makeBF16(H)
let out = dev.makeBuffer(length: 3 * H * 4, options: .storageModeShared)!
let small = dev.makeBuffer(length: 16, options: .storageModeShared)!

let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let pResOld = pipe("attn_res_old")
let pNormOld = pipe("attn_res_norm_old")
let pEmpty = pipe("empty_stage")

let cases: [(String, MTLComputePipelineState, Bool, ResArgs)] = [
    ("res3", pResOld, false, ResArgs(nsrc: 5, nq: 3, add: 5, src: (0, 1, 2, 3, 4, 0))),
    ("norm_add", pNormOld, true, ResArgs(nsrc: 5, nq: 1, add: 5, src: (0, 1, 2, 3, 4, 0))),
]

func bind(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState, isNorm: Bool, _ a: ResArgs) {
    e.setComputePipelineState(p)
    e.setBuffer(R, offset: 0, index: 0)
    e.setBuffer(Q, offset: 0, index: 1)
    var aa = a
    if isNorm {
        e.setBuffer(w, offset: 0, index: 2)
        e.setBuffer(out, offset: 0, index: 3)
        e.setBytes(&aa, length: MemoryLayout<ResArgs>.size, index: 4)
    } else {
        e.setBuffer(out, offset: 0, index: 2)
        e.setBytes(&aa, length: MemoryLayout<ResArgs>.size, index: 3)
    }
}

func runOld(_ p: MTLComputePipelineState, isNorm: Bool, _ a: ResArgs,
            reps: Int, concurrent: Bool) -> Double {
    let cb = queue.makeCommandBuffer()!
    let e: MTLComputeCommandEncoder
    if concurrent {
        let pass = MTLComputePassDescriptor()
        pass.dispatchType = .concurrent
        e = cb.makeComputeCommandEncoder(descriptor: pass)!
    } else {
        e = cb.makeComputeCommandEncoder()!
    }
    bind(e, p, isNorm: isNorm, a)
    for _ in 0..<reps {
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}

func runProfileStyle(_ p: MTLComputePipelineState, isNorm: Bool, _ a: ResArgs, n: Int) -> [Double] {
    let d = MTLCounterSampleBufferDescriptor()
    d.counterSet = dev.counterSets!.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }!
    d.sampleCount = n * 2
    d.storageMode = .shared
    let samples = try! dev.makeCounterSampleBuffer(descriptor: d)
    let cb = queue.makeCommandBuffer()!
    for i in 0..<n {
        let pass = MTLComputePassDescriptor()
        pass.dispatchType = .concurrent
        let att = pass.sampleBufferAttachments[0]!
        att.sampleBuffer = samples
        att.startOfEncoderSampleIndex = i * 2
        att.endOfEncoderSampleIndex = i * 2 + 1
        let e = cb.makeComputeCommandEncoder(descriptor: pass)!
        bind(e, p, isNorm: isNorm, a)
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
        e.endEncoding()
    }
    cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    let data = try! samples.resolveCounterRange(0..<n * 2)!
    let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
    return (0..<n).map { Double(t[$0 * 2 + 1] - t[$0 * 2]) / 1e3 } // us
}

func gap() {
    // Heat the clocks a little before the short-burst comparisons; each measurement
    // still reports its own GPU interval. Total probe GPU time stays well below 2 s.
    for c in cases { _ = runOld(c.1, isNorm: c.2, c.3, reps: 500, concurrent: true) }
    for c in cases {
        let p = c.1, isNorm = c.2, a = c.3
        var outLines: [String] = []
        for (label, reps, concurrent) in [
            ("serial20", 20, false), ("serial1000", 1000, false),
            ("concurrent20", 20, true), ("concurrent1000", 1000, true),
        ] {
            var xs: [Double] = []
            for _ in 0..<3 { xs.append(runOld(p, isNorm: isNorm, a, reps: reps, concurrent: concurrent)) }
            outLines.append(String(format: "GAP %@ %@_us=%.3f", c.0, label, median(xs)))
        }
        let prof = runProfileStyle(p, isNorm: isNorm, a, n: 256)
        outLines.append(String(format: "GAP %@ profile_median_us=%.3f profile_mean_us=%.3f", c.0,
                               median(prof), prof.reduce(0, +) / Double(prof.count)))
        for l in outLines { print(l) }
    }
}

func dispatchEmpty(_ e: MTLComputeCommandEncoder, groups: Int, threads: Int, barrier: Bool) -> Int {
    e.setComputePipelineState(pEmpty)
    e.setBuffer(small, offset: 0, index: 0)
    for _ in 0..<groups {
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        if barrier { e.memoryBarrier(scope: .buffers) }
    }
    return groups
}

func runEmpty(groups: Int, threads: Int, barrier: Bool, reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    e.setComputePipelineState(pEmpty)
    e.setBuffer(small, offset: 0, index: 0)
    for _ in 0..<reps {
        e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        if barrier { e.memoryBarrier(scope: .buffers) }
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}

func floor() {
    for threads in [32, 256] {
        for groups in [1, 9, 24, 64] {
            var b: [Double] = [], nb: [Double] = []
            for _ in 0..<5 {
                b.append(runEmpty(groups: groups, threads: threads, barrier: true, reps: 500))
                nb.append(runEmpty(groups: groups, threads: threads, barrier: false, reps: 500))
            }
            print(String(format: "FLOOR groups=%d threads=%d barrier_us=%.3f no_barrier_us=%.3f",
                         groups, threads, median(b), median(nb)))
        }
    }
}

if mode == "gap" || mode == "all" { gap() }
if mode == "floor" || mode == "all" { floor() }
