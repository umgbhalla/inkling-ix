// Later-pass MLP residual + pair normalization, Engine.swift L4 and L20-L22 [S].
import Foundation
import Metal

let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let url = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
let lib = try gpu.makeLibrary(URL: url.appendingPathComponent("norm.metallib"))
let names = ["attn_res", "pair_norm", "message_separate", "message_fused", "residual_separate", "residual_fused"]
let pipes = try Dictionary(uniqueKeysWithValues: names.map {
    ($0, try gpu.makeComputePipelineState(function: lib.makeFunction(name: $0)!))
})
let h = 2304, count = 96
typealias Ref = (MTLBuffer, Int)
func buffer(_ rows: Int) -> MTLBuffer {
    gpu.makeBuffer(length: rows * h * 4, options: .storageModeShared)!
}
func ref(_ b: MTLBuffer, _ row: Int) -> Ref { (b,row * h * 4) }
func command(_ body: (MTLComputeCommandEncoder) -> Void) -> MTLCommandBuffer {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let enc = cb.makeComputeCommandEncoder(descriptor: pass)!
    body(enc)
    enc.endEncoding()
    return cb
}
var gpuTime = 0.0
func submit(_ cb: MTLCommandBuffer) -> Double {
    precondition(gpuTime < 1.5)
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU error \(String(describing: cb.error))") }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    precondition(dt > 0 && dt < 0.5)
    gpuTime += dt
    return dt * 1e6 / Double(count)
}
func launch(_ e: MTLComputeCommandEncoder, _ name: String, _ refs: [Ref], _ args: [Int32]? = nil) {
    e.setComputePipelineState(pipes[name]!)
    for (i,r) in refs.enumerated() { e.setBuffer(r.0,offset:r.1,index:i) }
    if let args { args.withUnsafeBytes { e.setBytes($0.baseAddress!,length:$0.count,index:refs.count) } }
    e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1),
        threadsPerThreadgroup:MTLSize(width:args == nil ? 256 : 768,height:1,depth:1))
}
var seed: UInt32 = 97
func sample() -> Float {
    seed = seed &* 1664525 &+ 1013904223
    return Float(Int32(bitPattern:seed)) * 0x1p-31
}
func bits(_ x: Float) -> UInt32 {
    let u = x.bitPattern
    return (u &+ 0x7fff &+ ((u >> 16) & 1)) >> 16
}

// Repeat a single lane across all lanes so the SIMD sum is an exact scaling.
// CPU candidates need to separate the actual GPU variants to count as witnesses.
func calibration() -> String {
    let source = buffer(32), original = buffer(64), separate = buffer(32), fused = buffer(32)
    let p = source.contents().bindMemory(to:Float.self,capacity:32*h)
    var n = 0
    func gain(_ s: Float) -> Float {
        var total: Float = 0
        for _ in 0..<8 { total += s * 32 }
        return 1 / sqrt(total / Float(h) + 1e-6)
    }
    var row = [Float](repeating:0,count:9)
    for _ in 0..<2_000_000 {
        var a: Float = 0, b: Float = 0
        for k in 0..<9 {
            let x = sample()
            row[k] = x
            a += x * x
            b = b.addingProduct(x,x)
        }
        if a == b { continue }
        let r = gain(a), s = gain(b)
        if r == s || !row.contains(where:{ bits($0*r) != bits($0*s) }) { continue }
        for i in 0..<h { p[n*h+i] = row[i/256] }
        n += 1
        if n == 32 { break }
    }
    precondition(n >= 4, "No CPU rounding witnesses")
    _ = submit(command { enc in
        for i in 0..<n {
            let r = ref(source,i)
            launch(enc,"pair_norm",[r,r,ref(original,i*2)])
            launch(enc,"message_separate",[r,ref(separate,i)])
            launch(enc,"message_fused",[r,ref(fused,i)])
        }
    })
    var different = 0, sameSeparate = true, sameFused = true
    for i in 0..<n {
        let a = separate.contents() + i*h*4, b = fused.contents() + i*h*4
        if memcmp(a,b,h*4) != 0 { different += 1 }
        for j in 0..<2 {
            let base = original.contents() + (i*2+j)*h*4
            if memcmp(base,a,h*4) != 0 { sameSeparate = false }
            if memcmp(base,b,h*4) != 0 { sameFused = false }
        }
    }
    print("[M] candidates=\(n) GPU_witnesses=\(different) matches_separate=\(sameSeparate) matches_fma=\(sameFused)")
    precondition(different > 0 && sameSeparate != sameFused, "Inconclusive square-add contraction")
    return sameSeparate ? "separate" : "fused"
}
let mode = calibration()
let r = buffer(8*count), q = buffer(count), stream = buffer(3*count), msg = buffer(4*count)
for buf in [r,q,stream,msg] {
    let p = buf.contents().bindMemory(to:Float.self,capacity:buf.length/4)
    for i in 0..<(buf.length/4) { p[i] = sample() }
}
let rp = r.contents().assumingMemoryBound(to:Float.self)
let qp = q.contents().assumingMemoryBound(to:Float.self)
for i in 0..<count {
    for j in 0..<h {
        if i < 24 { qp[i*h+j] = 0 }
        for slot in 0..<8 {
            let k = (i*8+slot)*h+j
            switch i {
            case 0: rp[k] = 0
            case 1: rp[k] = 1
            case 2: rp[k] = slot % 2 == 0 ? 1 : -1
            case 3: rp[k] *= 0.001
            case 24..<48: rp[k] = Float(bitPattern:bits(rp[k]) << 16)
            case 48..<72: if slot == 0 { rp[k] = qp[i*h+j] }
            default: break
            }
        }
    }
}
struct Outputs {
    let u = buffer(count), pair = buffer(count*8)
}
let base = Outputs(), trial = Outputs()
func arguments(_ site: Int) -> [Int32] {
    let layer = 6 + site % 12
    let first: Int32 = (site / 12) % 2 == 0 ? 5 : 2
    let src: [Int32]
    switch layer {
    case 6: src = [0,1,7]
    case 7...11: src = [0,1,first]
    case 12: src = [0,1,first,7]
    default: src = [0,1,first,first+1]
    }
    return [Int32(src.count),1,layer % 6 == 0 ? -1 : 7] + src + [Int32](repeating:0,count:6-src.count)
}
func encode(_ split: Bool, _ earlyOnly: Bool, _ reversed: Bool) -> MTLCommandBuffer {
    let dest = split ? trial : base
    return command { enc in
        for j in 0..<count {
            let i = reversed ? count-1-j : j
            func pair(_ slot: Int) -> Ref { ref(dest.pair,8*i+2*slot) }
            func message(_ slot: Int) -> Ref { ref(msg,4*i+slot) }
            for (index,slot) in [0,2,3].enumerated() {
                let d = (i % 12) % 6 == 5 ? index : 0
                launch(enc,"pair_norm",[ref(stream,3*i+d),message(slot),pair(slot)])
            }
            if split { launch(enc,"message_"+mode,[message(1),ref(dest.pair,8*i+3)]) }
            enc.memoryBarrier(scope:.buffers)
            if earlyOnly { continue }
            let inputs = [ref(r,8*i),ref(q,i),ref(dest.u,i)]
            if split {
                launch(enc,"residual_"+mode,inputs+[pair(1)],arguments(i))
            } else {
                launch(enc,"attn_res",inputs,arguments(i))
                enc.memoryBarrier(scope:.buffers)
                launch(enc,"pair_norm",[ref(dest.u,i),message(1),pair(1)])
            }
            enc.memoryBarrier(scope:.buffers)
        }
    }
}
func compare(_ x: MTLBuffer, _ y: MTLBuffer, _ name: String) {
    if memcmp(x.contents(),y.contents(),x.length) == 0 { return }
    let p = x.contents().assumingMemoryBound(to:UInt32.self), q = y.contents().assumingMemoryBound(to:UInt32.self)
    let i = (0..<(x.length/4)).first { p[$0] != q[$0] }!
    fatalError("[M] mismatch \(name) row=\(i/h) channel=\(i%h) A=\(p[i]) B=\(q[i])")
}
func median(_ xs: [Double]) -> Double {
    let s = xs.sorted()
    return (s[(s.count-1)/2] + s[s.count/2])/2
}
for i in 0..<16 {
    autoreleasepool {
        let dt = submit(encode(i%2 == 1,false,false))
        print("[M] warm=\(i) us_per_site=\(dt)")
    }
}
var keep = true
for early in [false,true] {
    var ab = [Double](), ba = [Double]()
    for i in 0..<24 {
        autoreleasepool {
            if !early {
                for buf in [base.u,base.pair] { memset(buf.contents(),0xff,buf.length) }
                for buf in [trial.u,trial.pair] { memset(buf.contents(),0xee,buf.length) }
            }
            let reverse = (i/2)%2 == 1
            let a = encode(false,early,reverse), b = encode(true,early,reverse)
            let firstA = i%2 == 0
            let x = submit(firstA ? a : b)
            let y = submit(firstA ? b : a)
            if !early {
                compare(base.u,trial.u,"u")
                compare(base.pair,trial.pair,"pair")
            }
            let delta = firstA ? x-y : y-x
            if firstA { ab.append(delta) } else { ba.append(delta) }
            print("[M] early_only=\(early) pair=\(i) order=\(firstA ? "AB" : "BA") base_us=\(firstA ? x : y) split_us=\(firstA ? y : x) saved_us=\(delta)")
        }
    }
    let worst = min(median(ab),median(ba))
    keep = keep && worst >= (early ? -0.3 : 1.5)
    print("[M] early_only=\(early) AB_us=\(median(ab)) BA_us=\(median(ba)) pooled_us=\(median(ab+ba))")
}
print("[M] result=\(keep ? "KEEP" : "KILL") mode=\(mode) bytes=equal sites=\(count) gpu_s=\(gpuTime)")
