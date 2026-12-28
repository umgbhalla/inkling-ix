// One-token attention slice. All shapes and offsets follow Engine.swift [S].
// Use real checkpoint weights and independent synthetic activations for each visit.
import Foundation
import Metal

typealias Ref = (MTLBuffer, Int)
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let here = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
let library = try gpu.makeLibrary(URL: here.appendingPathComponent("gate.metallib"))
let pipes = try Dictionary(uniqueKeysWithValues:
    ["windowed", "gemv", "attention_all", "ungated", "apply_gate", "windowed_wo"].map { name in
        (name, try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!))
    })
let model = NSHomeDirectory() + "/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let original = Weights(model, gpu)
guard let table = DenseTable(library: "engine/build-instruct/ix.metallib", model: model,
                             original: original, device: gpu) else { fatalError("Packed table missing or stale") }

let visits = Array(0..<6) + Array(repeating: Array(6..<18), count: 3).flatMap { $0 } + Array(18..<24)
let h = 2304, cap = 1280, history = 32 * h
let sizes = [3072, 1024, 1024, 384, 3072, 24, 32, 32, 3072, 24 * cap, 3072, h]
var strideBytes = 0
let offsets = sizes.map { n in
    defer { strideBytes += (n * 4 + 255) / 256 * 256 }
    return strideBytes
}
func buffer(_ bytes: Int) -> MTLBuffer {
    gpu.makeBuffer(length: bytes, options: .storageModeShared)!
}

// Distinct, deterministic signed BF16 inputs. Replaying the same position never
// reads a previous replay's current cache row or current history slot.
var seed: UInt32 = 71
func sample() -> Float {
    seed = seed &* 1664525 &+ 1013904223
    let value = Float(Int32(bitPattern: seed)) * 0x1p-31
    return Float(bitPattern: value.bitPattern & 0xffff0000)
}
func inputs(_ n: Int) -> MTLBuffer {
    let b = buffer(4 * n)
    let p = b.contents().bindMemory(to: Float.self, capacity: n)
    for i in 0..<n { p[i] = sample() }
    return b
}
let xi = inputs(visits.count * 3 * h)
let cacheBytes = cap * 1024 * 2
struct State {
    let work = buffer(strideBytes * visits.count)
    let past = buffer(3 * history * 4 * visits.count)
    let k = buffer(cacheBytes * visits.count)
    let v = buffer(cacheBytes * visits.count)
}
let a = State(), b = State()
for cache in [a.k, a.v] {
    let p = cache.contents().bindMemory(to: UInt16.self, capacity: cache.length / 2)
    for i in 0..<(cache.length / 2) { p[i] = UInt16(sample().bitPattern >> 16) }
}
let hist = a.past.contents().bindMemory(to: Float.self, capacity: a.past.length / 4)
for i in 0..<(a.past.length / 4) { hist[i] = sample() }
for (x,y) in [(a.k,b.k), (a.v,b.v), (a.past,b.past)] {
    memcpy(y.contents(), x.contents(), x.length)
}

struct AttentionArgs {
    let pos, first, cap, dynamic: UInt32
    let tau: Float
}
struct WindowArgs { let cols, round, packed: UInt32 }

func encode(_ enc: MTLComputeCommandEncoder, _ state: State, _ split: Bool, _ pos: Int, _ visit: Int) {
    let layer = visits[visit], global = layer % 6 == 5
    let root = "layers.\(layer).", path = root + "attn."
    func raw(_ name: String) -> Ref { (original.buffer, original[path + name]) }
    func work(_ index: Int) -> Ref { (state.work, visit * strideBytes + offsets[index]) }
    func ring(_ index: Int) -> Ref { (state.past, (visit * 3 + index) * history * 4) }
    func launch(_ name: String, _ refs: [Ref], _ groups: Int, _ threads: Int) {
        enc.setComputePipelineState(pipes[name]!)
        for (i, r) in refs.enumerated() {
            // No gate read, not even a buffer binding, on the split attention path.
            if name == "ungated" && i == 16 { enc.setBuffer(nil, offset: 0, index: i) }
            else { enc.setBuffer(r.0, offset: r.1, index: i) }
        }
        enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
    func args<T>(_ input: T, _ index: Int) {
        var value = input
        withUnsafeBytes(of: &value) { enc.setBytes($0.baseAddress!, length: $0.count, index: index) }
    }
    func packed(_ name: String, _ refs: [Ref], _ round: UInt32 = 1) {
        let z = table.matrices[path + name + ".weight"]!
        args(WindowArgs(cols: UInt32(z.cols), round: round, packed: UInt32(z.packed)), refs.count + 1)
        enc.setBuffer(table.map, offset: z.map, index: refs.count + 2)
        launch(name == "wo_ud" ? "windowed_wo" : "windowed",
               [(table.compact, z.compact)] + refs, z.rows / 2, 32)
    }
    func small(_ name: String, _ input: Ref, _ output: Int) {
        args(SIMD2<UInt32>(UInt32(h), 1), 3)
        launch("gemv", [raw(name), input, work(output)], sizes[output] / 2, 32)
    }
    let x: Ref = (xi, visit * 3 * h * 4)
    let separate = global || (18..<42).contains(visit)
    let k: Ref = separate ? (xi, x.1 + h * 4) : x
    let v: Ref = separate ? (xi, x.1 + h * 8) : x
    packed("wq_du", [x, work(0)])
    packed("wk_dv", [k, work(1)])
    packed("wv_dv", [v, work(2)])
    packed("wr_du", [x, work(3)])
    if !split { packed("gate_attn", [x, work(4)]) }
    small("attn_sink_proj.weight", x, 5)
    if global {
        small("k_sconv.weight_proj", k, 6)
        small("v_sconv.weight_proj", v, 7)
    }
    enc.memoryBarrier(scope: .buffers)

    let suffix = global ? "static_w" : "weight"
    let row = visit * cacheBytes
    let refs: [Ref] = [work(1), work(2), ring(0), ring(1),
        raw("k_sconv." + suffix), raw("v_sconv." + suffix), work(6), work(7),
        (state.k, row), (state.v, row), work(0), work(3), raw("q_l2_clip.scale"),
        raw("rel_l2_clip.scale"), raw("rel_logits_proj.proj"), work(5), work(4),
        work(10), work(8), work(9)]
    args(AttentionArgs(pos: UInt32(pos), first: global ? 0 : UInt32(max(0, pos + 1 - 1024)),
                       cap: UInt32(cap), dynamic: global ? 1 : 0, tau: global ? 1 : 0), 20)
    launch(split ? "ungated" : "attention_all", refs, 24, 256)
    if split {
        packed("gate_attn", [x, work(4)])
        enc.memoryBarrier(scope: .buffers)
        launch("apply_gate", [work(10), work(4)], 24, 32)
    }
    enc.memoryBarrier(scope: .buffers)
    packed("wo_ud", [work(10), ring(2), (original.buffer, original[root + "attn_sconv.weight"]), work(11)], UInt32(pos))
    enc.memoryBarrier(scope: .buffers)
}

func commands(_ split: Bool, _ pos: Int) -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let enc = cb.makeComputeCommandEncoder(descriptor: pass)!
    for visit in visits.indices { encode(enc, split ? b : a, split, pos, visit) }
    enc.endEncoding()
    return cb
}

func check(_ pos: Int) {
    func same(_ x: MTLBuffer, _ y: MTLBuffer, _ offset: Int, _ n: Int, _ label: String) {
        let p = x.contents() + offset, q = y.contents() + offset
        if memcmp(p, q, n) != 0 {
            let i = (0..<n).first { p.load(fromByteOffset: $0, as: UInt8.self) != q.load(fromByteOffset: $0, as: UInt8.self) }!
            fatalError("MISMATCH [M] pos=\(pos) \(label) byte=\(offset+i)")
        }
    }
    for (i,l) in visits.enumerated() {
        for j in sizes.indices {
            if (j == 6 || j == 7 || j == 9) && l % 6 != 5 { continue }
            let offset = i * strideBytes + offsets[j]
            if j == 9 {
                for head in 0..<24 {
                    same(a.work,b.work,offset + head * cap * 4,(pos + 1) * 4,"score")
                }
            } else {
                same(a.work,b.work,offset,sizes[j] * 4,"visit=\(i) field=\(j)")
                if j == 10 || j == 11 {
                    let p = (a.work.contents() + offset).assumingMemoryBound(to: Float.self)
                    let floats = UnsafeBufferPointer(start: p, count: sizes[j])
                    precondition(floats.allSatisfy { $0.isFinite } && floats.contains { $0 != 0 })
                }
            }
        }
        let at = i * cacheBytes + pos * 2048
        same(a.k,b.k,at,2048,"K")
        same(a.v,b.v,at,2048,"V")
        for j in 0..<3 {
            let off = ((i * 3 + j) * history + pos % 32 * h) * 4
            same(a.past,b.past,off,(j == 2 ? h : 1024) * 4,"history")
        }
    }
}

var used = 0.0
func measure(_ cb: MTLCommandBuffer) -> Double {
    // Reserve ample time for the last in-flight slice. Never queue a backlog.
    precondition(used < 1.5, "GPU budget exhausted")
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU error: \(String(describing: cb.error))") }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    precondition(dt > 0 && dt < 0.5, "Abnormally slow GPU slice")
    used += dt
    return dt * 1000
}
func median(_ samples: [Double]) -> Double {
    let s = samples.sorted()
    return (s[(s.count-1)/2] + s[s.count/2]) / 2
}
for pos in [57,1199] {
    var ab = [Double](), ba = [Double]()
    for pair in -2..<8 {
        autoreleasepool {
            memset(a.work.contents(), 0xff, a.work.length)
            memset(b.work.contents(), 0xee, b.work.length)
            let x = commands(false,pos), y = commands(true,pos)
            let firstA = pair.isMultiple(of: 2)
            let first = measure(firstA ? x : y)
            let second = measure(firstA ? y : x)
            let (base, split) = firstA ? (first,second) : (second,first)
            check(pos)
            print("[M] pos=\(pos) pair=\(pair) order=\(firstA ? "AB" : "BA") base_ms=\(base) split_ms=\(split) saved_ms=\(base-split) bytes=equal")
            if pair >= 0 {
                if firstA { ab.append(base-split) } else { ba.append(base-split) }
            }
        }
    }
    let pass = min(median(ab),median(ba)) >= 0.2
    print("[M] pos=\(pos) AB_median_saved_ms=\(median(ab)) BA_median_saved_ms=\(median(ba)) pooled_saved_ms=\(median(ab+ba)) result=\(pass ? "KEEP" : "KILL")")
}
print("[M] total_gpu_s=\(used)")
