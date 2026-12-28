// One-token first expert projection plus SwiGLU. Shapes and FP8 table from Engine.swift [S].
import Foundation
import Metal

let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let lib = try gpu.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[0])
    .deletingLastPathComponent().appendingPathComponent("pair.metallib"))
let names = ["swiglu", "expert_nvfp4", "expert_mxfp8", "fused_nvfp4", "fused_mxfp8",
             "quant_nvfp4", "quant_mxfp8"]
let pipes = try Dictionary(uniqueKeysWithValues: names.map {
    ($0, try gpu.makeComputePipelineState(function: lib.makeFunction(name: $0)!))
})
let model = NSHomeDirectory() + "/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let w = Weights(model, gpu)
let h = 2304, slots = 8, count = 16, activations = slots * h / 2
func buffer(_ words: Int) -> MTLBuffer {
    gpu.makeBuffer(length: words * 4, options: .storageModeShared)!
}
let lut = buffer(256)
let fp8 = lut.contents().bindMemory(to: Float.self, capacity: 256)
for b in 0..<256 {
    let e = (b >> 3) & 15, m = Float(b & 7)
    let mag = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
    fp8[b] = b & 128 != 0 ? -mag : mag
}

let ids = buffer(count * slots), gamma = buffer(count * slots)
let input = buffer(count * h), xq = buffer(count * h)
let hidden = buffer(2 * activations)
let a = buffer(count * activations), b = buffer(count * activations)
let order = ids.contents().bindMemory(to: UInt32.self, capacity: count * slots)
let mix = gamma.contents().bindMemory(to: Float.self, capacity: count * slots)
let x = input.contents().bindMemory(to: Float.self, capacity: count * h)
for j in 0..<(count * slots) {
    // Odd multiplier permutes the entire set of experts. The mixture is
    // indexed by selection slot, deliberately different from expert number.
    order[j] = UInt32((j * 53 + 19) % 128)
    mix[j] = Float(1 + 2 * ((j + j / slots) % slots)) / 8
}
precondition(Set(UnsafeBufferPointer(start: order, count: count * slots)).count == count * slots)
var seed: UInt32 = 91
for j in 0..<(count * h) {
    seed = seed &* 1664525 &+ 1013904223
    let f = Float(Int32(bitPattern: seed)) * 0x1p-30
    x[j] = Float(bitPattern: f.bitPattern & 0xffff0000)
}

var used = 0.0
func submit(_ cb: MTLCommandBuffer) -> Double {
    precondition(used < 1.5, "GPU time budget")
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU: \(String(describing: cb.error))") }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    precondition(dt > 0 && dt < 0.5, "Abnormal GPU time")
    used += dt
    return dt * 1e6 / Double(count)
}
func grid(_ enc: MTLComputeCommandEncoder, _ groups: Int, _ width: Int) {
    enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: width, height: 1, depth: 1))
}
func quantize(_ format: String) {
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipes["quant_" + format]!)
    enc.setBuffer(input, offset: 0, index: 0)
    enc.setBuffer(xq, offset: 0, index: 1)
    if format == "nvfp4" { grid(enc, count, h / 16) }
    else { grid(enc, count * h / 32 / 128, 128) }
    enc.endEncoding()
    _ = submit(cb)
}
func commands(_ format: String, _ layer: Int, _ fused: Bool, _ start: Int) -> MTLCommandBuffer {
    let nv = format == "nvfp4"
    let key = "layers.\(layer).mlp.experts.w13_weight"
    precondition(w.shape(key) == [128,h,nv ? h / 2 : h])
    precondition(w.shape(key + "_scale") == [128,h,nv ? h / 16 : h / 32])
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let enc = cb.makeComputeCommandEncoder(descriptor: pass)!
    for i in 0..<count {
        let j = (start + i) % count, actOffset = j * activations * 4, slotOffset = j * slots * 4
        enc.setComputePipelineState(pipes[(fused ? "fused_" : "expert_") + format]!)
        enc.setBuffer(w.buffer, offset: w[key], index: 0)
        enc.setBuffer(w.buffer, offset: w[key + "_scale"], index: 1)
        if nv {
            enc.setBuffer(w.buffer, offset: w[key + "_amax"], index: 2)
            enc.setBuffer(w.buffer, offset: w[key + "_outer_scale_denominator"], index: 3)
        }
        enc.setBuffer(ids, offset: slotOffset, index: 4)
        enc.setBuffer(xq, offset: j * h * 4, index: 5)
        enc.setBuffer(fused ? b : hidden, offset: fused ? actOffset : 0, index: 6)
        var args = SIMD2<UInt32>(UInt32(h), 0)
        enc.setBytes(&args, length: 8, index: 7)
        enc.setBuffer(lut, offset: 0, index: 8)
        if fused { enc.setBuffer(gamma, offset: slotOffset, index: 9) }
        grid(enc, slots * h / 4, 32)
        enc.memoryBarrier(scope: .buffers)
        if !fused {
            enc.setComputePipelineState(pipes["swiglu"]!)
            enc.setBuffer(hidden, offset: 0, index: 0)
            enc.setBuffer(gamma, offset: slotOffset, index: 1)
            enc.setBuffer(a, offset: actOffset, index: 2)
            grid(enc, activations / 256, 256)
            enc.memoryBarrier(scope: .buffers)
        }
    }
    enc.endEncoding()
    return cb
}

func check() {
    let p = a.contents().assumingMemoryBound(to: Float.self)
    let q = b.contents().assumingMemoryBound(to: Float.self)
    if memcmp(p,q,a.length) != 0 {
        let i = (0..<(count * activations)).first { p[$0].bitPattern != q[$0].bitPattern }!
        fatalError("[M] mismatch set=\(i / activations) index=\(i % activations) A=\(p[i].bitPattern) B=\(q[i].bitPattern)")
    }
    for j in 0..<count {
        let row = UnsafeBufferPointer(start: p + j * activations, count: activations)
        precondition(row.allSatisfy { $0.isFinite } && row.contains { $0 != 0 })
    }
}
func median(_ values: [Double]) -> Double {
    let s = values.sorted()
    return (s[(s.count - 1) / 2] + s[s.count / 2]) / 2
}

for (format,layer) in [("nvfp4",0), ("mxfp8",21)] {
    quantize(format)
    var ab = [Double](), ba = [Double]()
    for pair in -2..<24 {
        autoreleasepool {
            memset(a.contents(),0xff,a.length)
            memset(b.contents(),0xee,b.length)
            let start = ((pair + 2) / 2 * 7) % count
            let base = commands(format,layer,false,start), fused = commands(format,layer,true,start)
            let firstA = pair.isMultiple(of: 2)
            let first = submit(firstA ? base : fused)
            let second = submit(firstA ? fused : base)
            let (old,new) = firstA ? (first,second) : (second,first)
            check()
            print("[M] \(format) layer=\(layer) pair=\(pair) order=\(firstA ? "AB" : "BA") base_us=\(old) fused_us=\(new) saved_us=\(old-new) bytes=equal")
            if pair >= 0 {
                if firstA { ab.append(old-new) } else { ba.append(old-new) }
            }
        }
    }
    let keep = min(median(ab), median(ba)) >= 1.5
    print("[M] \(format) sets=\(count) AB_median_saved_us=\(median(ab)) BA_median_saved_us=\(median(ba)) pooled_saved_us=\(median(ab+ba)) result=\(keep ? "KEEP" : "KILL")")
}
print("[M] total_gpu_s=\(used)")
