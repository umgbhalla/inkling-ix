import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 2 {
    print("usage: stage_chain_probe <attn_res_split.metallib> <quant_probe.metallib> <stage_chain.metallib>")
    exit(2)
}
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let H = 2304
let L = 96
let rounds = 5

struct ResArgs {
    var nsrc, nq: UInt32
    var add: Int32
    var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
}
precondition(MemoryLayout<ResArgs>.size == 36)
struct SmallArgs { var which: UInt32 }

func makeFloat(_ n: Int, phase: Float, scale: Float = 1.0) -> MTLBuffer {
    let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
    let p = b.contents().bindMemory(to: Float.self, capacity: n)
    for i in 0..<n { p[i] = scale * (0.8 * sinf(Float(i) * 0.0137 + phase) + 0.2 * cosf(Float(i) * 0.0071)) }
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

let x = makeFloat(H, phase: 0.2)
let d = makeFloat(H, phase: 1.1)
let m = makeFloat(H, phase: 2.3)
let w = makeBF16(H)
let y = makeFloat(H, phase: 0.0)
let n = makeFloat(2 * H, phase: 0.0)
let yAlt = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
let nAlt = dev.makeBuffer(length: 2 * H * 4, options: .storageModeShared)!
let zeta = makeFloat(128, phase: 0.7)
let bias = makeFloat(128, phase: 1.9)
let ids = dev.makeBuffer(length: 8 * 4, options: .storageModeShared)!
let gamma = makeFloat(8, phase: 0.3)
let R = makeFloat(16 * H, phase: 0.4)
let Q = makeFloat(3 * H, phase: 1.4)
let aout = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
let qin = makeFloat(H, phase: 2.0)
let qout = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
let heavyIn = dev.makeBuffer(length: 20 * 1024 * 1024, options: .storageModeShared)!
let heavyOut = dev.makeBuffer(length: 1152 * 32 * 4, options: .storageModeShared)!
do {
    let p = heavyIn.contents().bindMemory(to: SIMD4<Float>.self, capacity: 20 * 1024 * 1024 / 16)
    for i in 0..<(20 * 1024 * 1024 / 16) {
        let f = Float(i % 1024) * 0.001
        p[i] = SIMD4<Float>(f, f + 0.1, f + 0.2, f + 0.3)
    }
}

func library(_ path: String) -> MTLLibrary {
    try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
}
let libA = library(args[1])
let libQ = library(args[2])
let libS = library(args[3])
func pipe(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let pRms = pipe(libS, "chain_rms_norm")
let pPair = pipe(libS, "chain_pair_norm")
let pRoute = pipe(libS, "chain_route")
let pAttnNorm = pipe(libA, "attn_res_norm_old")
let pQuantNv = pipe(libQ, "quant_nvfp4_old")
let pQuantMx = pipe(libQ, "quant_mxfp8_old")
let pHeavy = pipe(libS, "heavy_read")
let pSwitch = pipe(libS, "small_switch")

enum K {
    case rms, pair, route, attnNorm, quantNv, quantMx, heavy
    case switchRms, switchPair, freshRms, freshPair
}

func encodeStage(_ e: MTLComputeCommandEncoder, _ k: K, whichOut: MTLBuffer? = nil,
                 pairOut: MTLBuffer? = nil, rmsOut: MTLBuffer? = nil) {
    let one = MTLSize(width: 1, height: 1, depth: 1)
    func groups(_ n: Int, _ threads: Int) {
        e.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
    switch k {
    case .rms:
        e.setComputePipelineState(pRms); e.setBuffer(x, offset: 0, index: 0)
        e.setBuffer(w, offset: 0, index: 1); e.setBuffer(rmsOut ?? y, offset: 0, index: 2)
        groups(1, 256)
    case .pair:
        e.setComputePipelineState(pPair); e.setBuffer(d, offset: 0, index: 0)
        e.setBuffer(m, offset: 0, index: 1); e.setBuffer(pairOut ?? n, offset: 0, index: 2)
        groups(1, 256)
    case .route:
        e.setComputePipelineState(pRoute); e.setBuffer(zeta, offset: 0, index: 0)
        e.setBuffer(bias, offset: 0, index: 1); e.setBuffer(ids, offset: 0, index: 2)
        e.setBuffer(gamma, offset: 0, index: 3); groups(1, 32)
    case .attnNorm:
        e.setComputePipelineState(pAttnNorm)
        e.setBuffer(R, offset: 0, index: 0); e.setBuffer(Q, offset: 0, index: 1)
        e.setBuffer(w, offset: 0, index: 2); e.setBuffer(aout, offset: 0, index: 3)
        var a = ResArgs(nsrc: 5, nq: 1, add: 5, src: (0, 1, 2, 3, 4, 0))
        e.setBytes(&a, length: MemoryLayout<ResArgs>.size, index: 4)
        groups(1, 768)
    case .quantNv:
        e.setComputePipelineState(pQuantNv); e.setBuffer(qin, offset: 0, index: 0)
        e.setBuffer(qout, offset: 0, index: 1); groups(1, H / 16)
    case .quantMx:
        e.setComputePipelineState(pQuantMx); e.setBuffer(qin, offset: 0, index: 0)
        e.setBuffer(qout, offset: 0, index: 1)
        e.dispatchThreads(MTLSize(width: H / 32, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: H / 32, height: 1, depth: 1))
    case .heavy:
        e.setComputePipelineState(pHeavy); e.setBuffer(heavyIn, offset: 0, index: 0)
        e.setBuffer(heavyOut, offset: 0, index: 1); groups(1152, 32)
    case .switchRms, .switchPair:
        e.setComputePipelineState(pSwitch)
        e.setBuffer(x, offset: 0, index: 0); e.setBuffer(w, offset: 0, index: 1)
        e.setBuffer(rmsOut ?? y, offset: 0, index: 2); e.setBuffer(d, offset: 0, index: 3)
        e.setBuffer(m, offset: 0, index: 4); e.setBuffer(pairOut ?? n, offset: 0, index: 5)
        var s = SmallArgs(which: k == .switchRms ? 0 : 1)
        e.setBytes(&s, length: MemoryLayout<SmallArgs>.size, index: 6)
        groups(1, 256)
    case .freshRms:
        e.setComputePipelineState(pRms); e.setBuffer(n, offset: 0, index: 0)
        e.setBuffer(w, offset: 0, index: 1); e.setBuffer(y, offset: 0, index: 2)
        groups(1, 256)
    case .freshPair:
        e.setComputePipelineState(pPair); e.setBuffer(y, offset: 0, index: 0)
        e.setBuffer(m, offset: 0, index: 1); e.setBuffer(n, offset: 0, index: 2)
        groups(1, 256)
    }
    _ = one
}

func runChain(_ stages: [K], continuous: Bool = false) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    for k in stages {
        encodeStage(e, k)
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e3 // ms
}

func measure(_ stages: [K]) -> Double {
    var xs: [Double] = []
    for _ in 0..<rounds { xs.append(runChain(stages)) }
    return median(xs)
}

func perStage(_ k: K, count: Int) -> Double {
    measure(Array(repeating: k, count: count)) * 1000.0 / Double(count) // us
}

// Warm the GPU clock before the chains.
_ = runChain(Array(repeating: .rms, count: 1000))
_ = runChain(Array(repeating: .heavy, count: 40))
_ = runChain(Array(repeating: .route, count: 1000))

let kernels: [(String, K)] = [
    ("rms", .rms), ("pair", .pair), ("route", .route), ("attn_norm", .attnNorm),
    ("quant_nv", .quantNv), ("quant_mx", .quantMx),
]
var t: [K: Double] = [:]
for (name, k) in kernels {
    t[k] = perStage(k, count: L)
    print(String(format: "ALONE %@ per_stage_us=%.3f", name, t[k]!))
}
let tH = measure(Array(repeating: .heavy, count: 12)) * 1000.0 / 12.0
print(String(format: "ALONE heavy per_stage_us=%.3f", tH))

func report(_ name: String, stages: [K], predUs: Double) {
    let ms = measure(stages)
    let measured = ms * 1000.0
    print(String(format: "CHAIN %@ stages=%d measured_us=%.1f pred_sum_us=%.1f delta_us=%.1f delta_per_stage_us=%.3f",
                 name, stages.count, measured, predUs, measured - predUs, (measured - predUs) / Double(stages.count)))
}

report("AAAA", stages: Array(repeating: .rms, count: L), predUs: Double(L) * t[.rms]!)
report("BBBB", stages: Array(repeating: .pair, count: L), predUs: Double(L) * t[.pair]!)
let abab: [K] = (0..<(L / 2)).flatMap { _ in [K.rms, K.pair] }
report("ABAB", stages: abab, predUs: Double(L / 2) * (t[.rms]! + t[.pair]!))
let cycle: [K] = [.rms, .pair, .route, .attnNorm, .quantNv, .quantMx]
let six: [K] = Array(repeating: cycle, count: L / 6).flatMap { $0 }
report("SIX", stages: six, predUs: Double(L / 6) * cycle.reduce(0) { $0 + t[$1]! })
let heavyA: [K] = (0..<12).flatMap { _ in [K.heavy, K.rms] }
report("HEAVY_A", stages: heavyA, predUs: 12.0 * (tH + t[.rms]!))
let fresh: [K] = (0..<(L / 2)).flatMap { _ in [K.freshRms, K.freshPair] }
report("FRESH_ABAB", stages: fresh, predUs: Double(L / 2) * (t[.rms]! + t[.pair]!))

// Remedy: one pipeline, selected by a constant value, for rms_norm/pair_norm.
let tSwR = perStage(.switchRms, count: L)
let tSwP = perStage(.switchPair, count: L)
print(String(format: "REMEDY switch_rms_us=%.3f switch_pair_us=%.3f", tSwR, tSwP))
let swAB: [K] = (0..<(L / 2)).flatMap { _ in [K.switchRms, K.switchPair] }
report("ABAB_SWITCH", stages: swAB, predUs: Double(L / 2) * (tSwR + tSwP))

// Byte-check the switch kernel against the separate kernels.
func runOne(_ k: K, out: MTLBuffer) -> [UInt8] {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    if k == .rms { encodeStage(e, .rms, rmsOut: out) }
    else if k == .switchRms { encodeStage(e, .switchRms, rmsOut: out) }
    else if k == .pair { encodeStage(e, .pair, pairOut: out) }
    else { encodeStage(e, .switchPair, pairOut: out) }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    let p = out.contents().bindMemory(to: UInt8.self, capacity: out.length)
    return Array(UnsafeBufferPointer(start: p, count: out.length))
}
let rmsBytes = runOne(.rms, out: yAlt)
let swRmsBytes = runOne(.switchRms, out: y)
let pairBytes = runOne(.pair, out: nAlt)
let swPairBytes = runOne(.switchPair, out: n)
print("REMEDY_BYTES rms=\(rmsBytes == swRmsBytes) pair=\(pairBytes == swPairBytes)")
