import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 2 || args.count > 3 {
    print("usage: quant_load_probe <quant_probe.metallib> [bit|timing|all]")
    exit(2)
}
let libPath = args[1]
let mode = args.count > 2 ? args[2] : "all"
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let H = 2304
let rows = 16
let routerRows = 128

struct GemvArgs { var cols: UInt32; var round: UInt32 }
precondition(MemoryLayout<GemvArgs>.size == 8)

func bfBits(_ x: Float) -> UInt16 {
    let u = x.bitPattern
    return UInt16((u &+ 0x7FFF + ((u >> 16) & 1)) >> 16)
}
func median(_ xs: [Double]) -> Double {
    let s = xs.sorted(); let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

// Test rows: varied random-like values, E2M1 ties, zeros, denormals, tiny/large mix.
func testValue(row: Int, i: Int) -> Float {
    let f = Float(i), r = Float(row)
    switch row % 5 {
    case 0:
        return 1.7 * sinf(f * 0.0137 + r) + 0.3 * cosf(f * 0.0071 - r)
    case 1:
        let vals: [Float] = [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0,
                             0.5, 1.0, 2.0, 3.0, 4.0, 6.0, -0.75, -1.75]
        return vals[(i + row * 7) % vals.count] * (i % 2 == 0 ? 13.0 : -13.0)
    case 2:
        return 0.0
    case 3:
        let bits = UInt32(1 + (i % 0x7fffff)) | ((i % 2 == 0) ? 0 : 0x80000000)
        return Float(bitPattern: bits)
    default:
        return sinf(f * 0.021 + r) * powf(10.0, Float((i % 13) - 6))
    }
}

// Buffers for 16 test rows and the real router shapes.
let xRows = dev.makeBuffer(length: rows * H * 4, options: .storageModeShared)!
do {
    let p = xRows.contents().bindMemory(to: Float.self, capacity: rows * H)
    for r in 0..<rows { for i in 0..<H { p[r * H + i] = testValue(row: r, i: i) } }
}
let xRouter = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
do {
    let p = xRouter.contents().bindMemory(to: Float.self, capacity: H)
    for i in 0..<H { p[i] = 1.1 * sinf(Float(i) * 0.0113) + 0.2 * cosf(Float(i) * 0.005) }
}
let RouterW = dev.makeBuffer(length: routerRows * H * 2, options: .storageModeShared)!
do {
    let p = RouterW.contents().bindMemory(to: UInt16.self, capacity: routerRows * H)
    for i in 0..<(routerRows * H) { p[i] = bfBits(0.5 * sinf(Float(i) * 0.0031) + 0.1) }
}
let yOld = dev.makeBuffer(length: rows * H * 4, options: .storageModeShared)!
let yNew = dev.makeBuffer(length: rows * H * 4, options: .storageModeShared)!
let yOneOld = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
let yOneNew = dev.makeBuffer(length: H * 4, options: .storageModeShared)!
let zeta = dev.makeBuffer(length: routerRows * 4, options: .storageModeShared)!

let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let pNvOld = pipe("quant_nvfp4_old"), pNvNew = pipe("quant_nvfp4_new")
let pMxOld = pipe("quant_mxfp8_old"), pMxNew = pipe("quant_mxfp8_new")
let pRouter = pipe("gemv_router")

func bindQuant(_ e: MTLComputeCommandEncoder, _ p: MTLComputePipelineState,
               x: MTLBuffer, y: MTLBuffer) {
    e.setComputePipelineState(p)
    e.setBuffer(x, offset: 0, index: 0)
    e.setBuffer(y, offset: 0, index: 1)
}
func dispatchQuant(_ e: MTLComputeCommandEncoder, isNV: Bool, count: Int) {
    if isNV {
        e.dispatchThreadgroups(MTLSize(width: count, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: H / 16, height: 1, depth: 1))
    } else {
        let n = count * (H / 32)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: min(n, 256), height: 1, depth: 1))
    }
}
func bindRouter(_ e: MTLComputeCommandEncoder, x: MTLBuffer) {
    e.setComputePipelineState(pRouter)
    e.setBuffer(RouterW, offset: 0, index: 0)
    e.setBuffer(x, offset: 0, index: 1)
    e.setBuffer(zeta, offset: 0, index: 2)
    var a = GemvArgs(cols: UInt32(H), round: 0)
    e.setBytes(&a, length: MemoryLayout<GemvArgs>.size, index: 3)
}
func dispatchRouter(_ e: MTLComputeCommandEncoder) {
    e.dispatchThreadgroups(MTLSize(width: routerRows / 2, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}

func runQuant(_ p: MTLComputePipelineState, isNV: Bool, x: MTLBuffer, y: MTLBuffer,
              count: Int, reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    bindQuant(e, p, x: x, y: y)
    for _ in 0..<reps {
        dispatchQuant(e, isNV: isNV, count: count)
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func runRouter(reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    bindRouter(e, x: xRouter)
    for _ in 0..<reps {
        dispatchRouter(e)
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func runTogether(_ p: MTLComputePipelineState, isNV: Bool, reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    for _ in 0..<reps {
        bindRouter(e, x: xRouter)
        dispatchRouter(e)
        bindQuant(e, p, x: xRouter, y: yOneOld)
        dispatchQuant(e, isNV: isNV, count: 1)
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}

func bytesEqual(_ a: MTLBuffer, _ b: MTLBuffer, count: Int) -> Int {
    let pa = a.contents().bindMemory(to: UInt8.self, capacity: count)
    let pb = b.contents().bindMemory(to: UInt8.self, capacity: count)
    for i in 0..<count where pa[i] != pb[i] { return i }
    return -1
}
func runOne(_ p: MTLComputePipelineState, isNV: Bool, x: MTLBuffer, y: MTLBuffer, count: Int) {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    bindQuant(e, p, x: x, y: y)
    dispatchQuant(e, isNV: isNV, count: count)
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
}

func bitChecks() {
    let total = rows * H * 4
    for (name, isNV, po, pn) in [
        ("quant_nvfp4", true, pNvOld, pNvNew),
        ("quant_mxfp8", false, pMxOld, pMxNew),
    ] {
        for order in ["old_first", "new_first"] {
            memset(yOld.contents(), 0, yOld.length)
            memset(yNew.contents(), 0, yNew.length)
            if order == "old_first" {
                runOne(po, isNV: isNV, x: xRows, y: yOld, count: rows)
                runOne(pn, isNV: isNV, x: xRows, y: yNew, count: rows)
            } else {
                runOne(pn, isNV: isNV, x: xRows, y: yNew, count: rows)
                runOne(po, isNV: isNV, x: xRows, y: yOld, count: rows)
            }
            let bad = bytesEqual(yOld, yNew, count: total)
            if bad >= 0 { print("BYTE_MATCH \(name) order=\(order) false first_byte=\(bad)"); exit(1) }
            print("BYTE_MATCH \(name) order=\(order) true bytes=\(total)")
        }
    }
}

func timing() {
    // Warm the GPU clock first, like the previous probe.
    _ = runQuant(pNvOld, isNV: true, x: xRouter, y: yOneOld, count: 1, reps: 2000)
    _ = runQuant(pMxOld, isNV: false, x: xRouter, y: yOneOld, count: 1, reps: 2000)
    _ = runRouter(reps: 2000)

    let rounds = 4, reps = 300
    for (name, isNV, po, pn) in [
        ("quant_nvfp4", true, pNvOld, pNvNew),
        ("quant_mxfp8", false, pMxOld, pMxNew),
    ] {
        var allO: [Double] = [], allN: [Double] = []
        for order in ["old_first", "new_first"] {
            var ot: [Double] = [], nt: [Double] = []
            for _ in 0..<rounds {
                if order == "old_first" {
                    ot.append(runQuant(po, isNV: isNV, x: xRouter, y: yOneOld, count: 1, reps: reps))
                    nt.append(runQuant(pn, isNV: isNV, x: xRouter, y: yOneOld, count: 1, reps: reps))
                } else {
                    nt.append(runQuant(pn, isNV: isNV, x: xRouter, y: yOneOld, count: 1, reps: reps))
                    ot.append(runQuant(po, isNV: isNV, x: xRouter, y: yOneOld, count: 1, reps: reps))
                }
            }
            allO += ot; allN += nt
            print(String(format: "QUANT %@ order=%@ old_us=%.3f new_us=%.3f speedup=%.3fx saved_us=%.3f",
                         name, order, median(ot), median(nt), median(ot) / median(nt), median(ot) - median(nt)))
        }
        print(String(format: "QUANT %@ overall old_us=%.3f new_us=%.3f speedup=%.3fx saved_us=%.3f",
                     name, median(allO), median(allN), median(allO) / median(allN), median(allO) - median(allN)))

        // Router + quantiser stage: apart and together (same concurrent encoder, no barrier between).
        var rs: [Double] = []
        for _ in 0..<rounds { rs.append(runRouter(reps: reps)) }
        var to: [Double] = [], tn: [Double] = []
        for _ in 0..<rounds {
            to.append(runTogether(po, isNV: isNV, reps: reps))
            tn.append(runTogether(pn, isNV: isNV, reps: reps))
            tn.append(runTogether(pn, isNV: isNV, reps: reps))
            to.append(runTogether(po, isNV: isNV, reps: reps))
        }
        print(String(format: "STAGE %@ router_alone_us=%.3f old_together_us=%.3f new_together_us=%.3f",
                     name, median(rs), median(to), median(tn)))
    }
    var rs: [Double] = []
    for _ in 0..<rounds { rs.append(runRouter(reps: reps)) }
    print(String(format: "STAGE router_alone_us=%.3f", median(rs)))
}

if mode == "bit" || mode == "all" { bitChecks() }
if mode == "timing" || mode == "all" { timing() }
