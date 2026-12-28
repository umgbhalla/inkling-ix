// One-token attention slice. All shapes and offsets follow Engine.swift [S].
// Use real checkpoint weights and independent synthetic activations for each visit.
import Foundation
import Metal

typealias Ref = (MTLBuffer, Int)
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let here = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
let library = try gpu.makeLibrary(URL: here.appendingPathComponent("chains.metallib"))
let pipes = try Dictionary(uniqueKeysWithValues:
    ["windowed", "gemv", "attention_all", "ungated", "apply_gate", "windowed_wo",
     "ref_scores", "prepare_chains", "scores_by_chain", "values_by_chain", "join_chains"].map { name in
        (name, try gpu.makeComputePipelineState(function: library.makeFunction(name: name)!))
    })
let model = NSHomeDirectory() + "/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let original = Weights(model, gpu)
guard let table = DenseTable(library: "engine/build-instruct/ix.metallib", model: model,
                             original: original, device: gpu) else { fatalError("Packed table missing or stale") }

let visits = Array(0..<24)
let h = 2304, cap = 1536, history = 32 * h
let sizes = [3072, 1024, 1024, 384, 3072, 24, 32, 32, 3072, 24 * cap, 3072, h, 24 * 1024, 24 * 8, 24 * 8, 24 * 8 * 128]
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

enum Mode { case base, gate, chains, combined, reference }
func encode(_ enc: MTLComputeCommandEncoder, _ state: State, _ mode: Mode, _ pos: Int, _ visit: Int) {
    let lateGate = mode == .gate || mode == .combined
    let layer = visits[visit], global = layer % 6 == 5
    let root = "layers.\(layer).", path = root + "attn."
    func raw(_ name: String) -> Ref { (original.buffer, original[path + name]) }
    func work(_ index: Int) -> Ref { (state.work, visit * strideBytes + offsets[index]) }
    func ring(_ index: Int) -> Ref { (state.past, (visit * 3 + index) * history * 4) }
    func launch(_ name: String, _ refs: [Ref], _ groups: Int, _ threads: Int) {
        enc.setComputePipelineState(pipes[name]!)
        for (i, r) in refs.enumerated() {
            // No gate read, not even a buffer binding, on the split attention path.
            if (name == "ungated" || name == "prepare_chains") && i == 16 { enc.setBuffer(nil, offset: 0, index: i) }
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
    let separate = global
    let k: Ref = separate ? (xi, x.1 + h * 4) : x
    let v: Ref = separate ? (xi, x.1 + h * 8) : x
    packed("wq_du", [x, work(0)])
    packed("wk_dv", [k, work(1)])
    packed("wv_dv", [v, work(2)])
    packed("wr_du", [x, work(3)])
    if !lateGate { packed("gate_attn", [x, work(4)]) }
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
    let config = AttentionArgs(pos: UInt32(pos), first: global ? 0 : UInt32(max(0, pos + 1 - 1024)),
                               cap: UInt32(cap), dynamic: global ? 1 : 0, tau: global ? 1 : 0)
    args(config, 20)
    switch mode {
    case .chains, .combined:
        var prep = refs
        prep[17] = work(12)
        launch("prepare_chains", prep, 24, 256)
        enc.memoryBarrier(scope: .buffers)
        args(config, 5)
        launch("scores_by_chain", [work(8), (state.k, row), work(12), work(9), work(13)], 96, 64)
        if lateGate { packed("gate_attn", [x, work(4)]) }
        enc.memoryBarrier(scope: .buffers)
        args(config, 5)
        launch("values_by_chain", [(state.v, row), work(9), work(13), work(14), work(15)], 96, 64)
        enc.memoryBarrier(scope: .buffers)
        launch("join_chains", [work(13), work(14), work(15), work(5), work(4), work(10)], 24, 32)
    case .gate:
        launch("ungated", refs, 24, 256)
        packed("gate_attn", [x, work(4)])
        enc.memoryBarrier(scope: .buffers)
        launch("apply_gate", [work(10), work(4)], 24, 32)
    case .base, .reference:
        launch(mode == .base ? "attention_all" : "ref_scores", refs, 24, 256)
    }
    enc.memoryBarrier(scope: .buffers)
    packed("wo_ud", [work(10), ring(2), (original.buffer, original[root + "attn_sconv.weight"]), work(11)], UInt32(pos))
    enc.memoryBarrier(scope: .buffers)
}

func commands(_ state: State, _ mode: Mode, _ pos: Int) -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let enc = cb.makeComputeCommandEncoder(descriptor: pass)!
    for visit in visits.indices { encode(enc, state, mode, pos, visit) }
    enc.endEncoding()
    return cb
}

func check(_ pos: Int, localScores: Bool) {
    func same(_ x: MTLBuffer, _ y: MTLBuffer, _ offset: Int, _ n: Int, _ label: String) {
        let p = x.contents() + offset, q = y.contents() + offset
        if memcmp(p, q, n) != 0 {
            let i = (0..<n).first { p.load(fromByteOffset: $0, as: UInt8.self) != q.load(fromByteOffset: $0, as: UInt8.self) }!
            fatalError("MISMATCH [M] pos=\(pos) \(label) byte=\(offset+i)")
        }
    }
    for (i,l) in visits.enumerated() {
        for j in 0..<12 {
            if (j == 6 || j == 7 || (j == 9 && !localScores)) && l % 6 != 5 { continue }
            let offset = i * strideBytes + offsets[j]
            if j == 9 {
                for head in 0..<24 {
                    same(a.work,b.work,offset + head * cap * 4,(l % 6 == 5 ? pos + 1 : min(1024, pos + 1)) * 4,"score")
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
        let at = i * cacheBytes + (l % 6 == 5 ? pos : pos % 1280) * 2048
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
// Warm the clock and fault in the actual packed weights. All submissions,
// including the score reference and warmup, count against the same budget.
for i in 0..<12 {
    autoreleasepool {
        let dt = measure(commands(i.isMultiple(of: 2) ? a : b, .base, 1196))
        print("[M] warm=\(i) slice_ms=\(dt)")
    }
}

for pos in [1196, 1433, 700, 300, 57] {
    for (control, trial) in [(Mode.base,Mode.chains), (.gate,.combined)] {
        var ab = [Double](), ba = [Double]()
        for pair in -2..<6 {
            autoreleasepool {
                memset(a.work.contents(), 0xff, a.work.length)
                memset(b.work.contents(), 0xee, b.work.length)
                let x = commands(a,control,pos), y = commands(b,trial,pos)
                let firstA = pair.isMultiple(of: 2)
                let first = measure(firstA ? x : y)
                let second = measure(firstA ? y : x)
                let (base, split) = firstA ? (first,second) : (second,first)
                check(pos,localScores: false)
                let delta = (base - split) * 1000 / Double(visits.count)
                print("[M] pos=\(pos) control=\(control) trial=\(trial) pair=\(pair) order=\(firstA ? "AB" : "BA") base_ms=\(base) split_ms=\(split) saved_us_visit=\(delta) bytes=equal")
                if pair >= 0 {
                    if firstA { ab.append(delta) } else { ba.append(delta) }
                }
            }
        }
        // Local scores live in threadgroup memory in the original kernel.
        // The reference copies them to device memory for this check only.
        _ = measure(commands(a,.reference,pos))
        check(pos,localScores: true)
        let pass = min(median(ab),median(ba)) >= 6
        print("[M] pos=\(pos) trial=\(trial) AB_us=\(median(ab)) BA_us=\(median(ba)) pooled_us=\(median(ab+ba)) scores=equal threshold=\(pass ? "PASS" : "FAIL")")
    }
}
print("[M] total_gpu_s=\(used)")
