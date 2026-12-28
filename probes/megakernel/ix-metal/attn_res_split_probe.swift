import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 2 || args.count > 4 {
    print("usage: attn_res_split_probe <attn_res_split.metallib> [rounds] [reps]")
    exit(2)
}
let libPath = args[1]
let rounds = args.count > 2 ? Int(args[2])! : 10
let reps = args.count > 3 ? Int(args[3])! : 20
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let H = 2304

struct ResArgs {
    var nsrc: UInt32
    var nq: UInt32
    var add: Int32
    var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
}
precondition(MemoryLayout<ResArgs>.size == 36, "ResArgs layout mismatch")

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
    for i in 0..<n {
        p[i] = bfBits(0.5 + 0.45 * sinf(Float(i) * 0.011 + 0.3))
    }
    return b
}

let R = makeFloat(16 * H, phase: 0.2)
let Q = makeFloat(3 * H, phase: 1.1)
let w = makeBF16(H)
let outOld = dev.makeBuffer(length: 3 * H * 4, options: .storageModeShared)!
let outNew = dev.makeBuffer(length: 3 * H * 4, options: .storageModeShared)!

let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else {
        print("missing Metal function \(name)")
        exit(2)
    }
    return try! dev.makeComputePipelineState(function: fn)
}
let pOldRes = pipe("attn_res_old")
let pNewRes = pipe("attn_res_new3")
let pOldNorm = pipe("attn_res_norm_old")
let pNewNorm = pipe("attn_res_norm_new3")

func encodeRun(_ p: MTLComputePipelineState, isNorm: Bool, args a: ResArgs,
               out: MTLBuffer, grid: MTLSize, reps n: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let e = cb.makeComputeCommandEncoder()!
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
    for _ in 0..<n {
        e.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let err = cb.error {
        print("GPU error \(err)")
        exit(1)
    }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(n) // us per dispatch
}

func zero(_ b: MTLBuffer) {
    memset(b.contents(), 0, b.length)
}

func firstMismatch(_ nbytes: Int) -> Int {
    let a = outOld.contents().bindMemory(to: UInt8.self, capacity: nbytes)
    let b = outNew.contents().bindMemory(to: UInt8.self, capacity: nbytes)
    for i in 0..<nbytes where a[i] != b[i] { return i }
    return -1
}

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

struct Case {
    let name: String
    let args: ResArgs
    let isNorm: Bool
    let outBytes: Int
}

let cases: [Case] = [
    Case(name: "res2", args: ResArgs(nsrc: 5, nq: 2, add: 5, src: (0, 1, 2, 3, 4, 0)), isNorm: false, outBytes: 2 * H * 4),
    Case(name: "res3", args: ResArgs(nsrc: 5, nq: 3, add: 5, src: (0, 1, 2, 3, 4, 0)), isNorm: false, outBytes: 3 * H * 4),
    Case(name: "norm_add", args: ResArgs(nsrc: 5, nq: 1, add: 5, src: (0, 1, 2, 3, 4, 0)), isNorm: true, outBytes: H * 4),
    Case(name: "norm_noadd", args: ResArgs(nsrc: 5, nq: 1, add: -1, src: (0, 1, 2, 3, 4, 0)), isNorm: true, outBytes: H * 4),
]

let gridOld = MTLSize(width: 1, height: 1, depth: 1)
let gridNew = MTLSize(width: 3, height: 1, depth: 1)

for c in cases {
    let pOld = c.isNorm ? pOldNorm : pOldRes
    let pNew = c.isNorm ? pNewNorm : pNewRes
    let gOld = gridOld, gNew = c.isNorm ? gridNew : gridNew

    // Byte compare in both output orders: old then new, and new then old.
    for order in ["old_first", "new_first"] {
        zero(outOld); zero(outNew)
        if order == "old_first" {
            _ = encodeRun(pOld, isNorm: c.isNorm, args: c.args, out: outOld, grid: gOld, reps: 1)
            _ = encodeRun(pNew, isNorm: c.isNorm, args: c.args, out: outNew, grid: gNew, reps: 1)
        } else {
            _ = encodeRun(pNew, isNorm: c.isNorm, args: c.args, out: outNew, grid: gNew, reps: 1)
            _ = encodeRun(pOld, isNorm: c.isNorm, args: c.args, out: outOld, grid: gOld, reps: 1)
        }
        let bad = firstMismatch(c.outBytes)
        if bad >= 0 {
            let ao = outOld.contents().bindMemory(to: UInt8.self, capacity: c.outBytes)
            let an = outNew.contents().bindMemory(to: UInt8.self, capacity: c.outBytes)
            print("BYTE_MATCH \(c.name) order=\(order) false first_byte=\(bad) old=\(ao[bad]) new=\(an[bad])")
            exit(1)
        }
        print("BYTE_MATCH \(c.name) order=\(order) true bytes=\(c.outBytes)")
    }

    // Warmup both pipelines.
    _ = encodeRun(pOld, isNorm: c.isNorm, args: c.args, out: outOld, grid: gOld, reps: 3)
    _ = encodeRun(pNew, isNorm: c.isNorm, args: c.args, out: outNew, grid: gNew, reps: 3)

    var oldAll: [Double] = [], newAll: [Double] = []
    for order in ["old_first", "new_first"] {
        var ot: [Double] = [], nt: [Double] = []
        for _ in 0..<rounds {
            if order == "old_first" {
                ot.append(encodeRun(pOld, isNorm: c.isNorm, args: c.args, out: outOld, grid: gOld, reps: reps))
                nt.append(encodeRun(pNew, isNorm: c.isNorm, args: c.args, out: outNew, grid: gNew, reps: reps))
            } else {
                nt.append(encodeRun(pNew, isNorm: c.isNorm, args: c.args, out: outNew, grid: gNew, reps: reps))
                ot.append(encodeRun(pOld, isNorm: c.isNorm, args: c.args, out: outOld, grid: gOld, reps: reps))
            }
        }
        oldAll += ot; newAll += nt
        let mo = median(ot), mn = median(nt)
        print(String(format: "CASE %@ order=%@ old_us=%.3f new_us=%.3f speedup=%.3fx", c.name, order, mo, mn, mo / mn))
    }
    let mo = median(oldAll), mn = median(newAll)
    print(String(format: "CASE %@ overall old_us=%.3f new_us=%.3f speedup=%.3fx", c.name, mo, mn, mo / mn))
}
