import Foundation
import Metal
setbuf(stdout,nil)
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let url = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
let lib = try gpu.makeLibrary(URL: url.appendingPathComponent("chunk.metallib"))
let base = "attention_chunk"
let trials = ["attention_chunk_compact","device_three","shared_three","shared_one"]
let pipes = try Dictionary(uniqueKeysWithValues: ([base,"save_history"] + trials).map {
    ($0, try gpu.makeComputePipelineState(function: lib.makeFunction(name: $0)!))
})
// A slice spans five local visits and a global visit. Input scratch is
// strided as in Engine.swift, with disjoint records retained for checking.
let cap = 1536, stride = 431424, rows = 6, h = 2304
let slot = 24*cap+3072, kvWords = cap*1024
func buffer(_ n: Int) -> MTLBuffer { gpu.makeBuffer(length:n,options:.storageModeShared)! }
var seed: UInt32 = 17
func sample() -> UInt32 {
    seed = seed &* 1664525 &+ 1013904223
    return Float(Float(Int32(bitPattern:seed)) * 0x1p-31).bitPattern >> 16
}
func cache() -> MTLBuffer {
    let b = buffer(kvWords*rows*2)
    let p = b.contents().bindMemory(to:UInt16.self,capacity:b.length/2)
    for i in 0..<(b.length/2) { p[i] = UInt16(sample()) }
    return b
}
let keys = cache(), values = cache(), x = buffer(8*stride*4)
let input = x.contents().bindMemory(to:UInt32.self,capacity:x.length/4)
for i in 0..<(x.length/4) { input[i] = sample()<<16 }
struct Output {
    let scratch = buffer(8*stride*4), hist = buffer(2*rows*32*h*4)
    func clear() {
        memset(scratch.contents(),0xff,scratch.length)
        memset(hist.contents(),0xff,hist.length)
    }
}
let a = Output(), b = Output()
func encode(_ name: String, _ y: Output, _ pos: Int, _ n: Int, _ repeats: Int) -> MTLCommandBuffer {
    precondition(pos+n<=cap && n<=8)
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor:pass)!
    for _ in 0..<repeats {
        for i in 0..<rows {
            let start = i * slot
            for k in 0..<2 {
                e.setComputePipelineState(pipes["save_history"]!)
                e.setBuffer(x,offset:(start+33000+k*1024)*4,index:0)
                e.setBuffer(y.hist,offset:(2*i+k)*32*h*4,index:1)
                var args = SIMD4<UInt32>(UInt32(pos),UInt32(stride),UInt32(n),1024)
                e.setBytes(&args,length:16,index:2)
                e.dispatchThreads(MTLSize(width:1024*n,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
            }
            e.setComputePipelineState(pipes[name]!)
            e.setBuffer(x,offset:start*4,index:0)
            e.setBuffer(keys,offset:i*kvWords*2,index:1)
            e.setBuffer(values,offset:i*kvWords*2,index:2)
            e.setBuffer(x,offset:(start+3072)*4,index:3)
            e.setBuffer(x,offset:(start+27648)*4,index:4)
            e.setBuffer(x,offset:(start+27712)*4,index:5)
            e.setBuffer(y.scratch,offset:(start+3072)*4,index:6)
            e.setBuffer(y.scratch,offset:start*4,index:7)
            var args = SIMD4<UInt32>(UInt32(pos),UInt32(stride),UInt32(cap),i==5 ? 0 : 1024)
            e.setBytes(&args,length:16,index:8)
            let pitch = name == base || name == "shared_one" ? 24 : 8
            e.dispatchThreadgroups(MTLSize(width:n*pitch,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:256,height:1,depth:1))
            e.memoryBarrier(scope:.buffers)
        }
    }
    e.endEncoding()
    return cb
}
var used = 0.0
func submit(_ cb: MTLCommandBuffer, _ repeats: Int) -> Double {
    precondition(used < 1.5,"budget")
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU error \(String(describing:cb.error))") }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    precondition(dt > 0 && dt < 0.5)
    used += dt
    return dt * 1e3 * 48 / Double(rows*repeats)
}
func validate(_ pos: Int, _ n: Int, _ name: String) {
    for (l,r) in [(a.scratch,b.scratch),(a.hist,b.hist)] {
        if memcmp(l.contents(),r.contents(),l.length) != 0 {
            let p = l.contents().assumingMemoryBound(to:UInt32.self)
            let q = r.contents().assumingMemoryBound(to:UInt32.self)
            let i = (0..<(l.length/4)).first { p[$0] != q[$0] }!
            fatalError("[M] mismatch \(name) pos=\(pos) n=\(n) word=\(i) A=\(p[i]) B=\(q[i])")
        }
    }
    let p = a.scratch.contents().assumingMemoryBound(to:Float.self)
    for t in 0..<n {
        for j in 0..<rows {
            let start = t*stride+j*slot
            let length = j==5 ? pos+t+1 : min(pos+t+1,1024)
            let output = UnsafeBufferPointer(start:p+start,count:3072)
            precondition(output.allSatisfy { $0.isFinite } && output.contains { $0 != 0 })
            for head in 0..<24 {
                let scores = UnsafeBufferPointer(start:p+start+3072+head*cap,count:length)
                precondition(scores.allSatisfy { $0.isFinite })
            }
        }
    }
}
func median(_ v: [Double]) -> Double {
    let s = v.sorted()
    return (s[(s.count-1)/2]+s[s.count/2])/2
}
for name in trials {
    print("[S] kernel=\(name) [M] tg_bytes=\(pipes[name]!.staticThreadgroupMemoryLength)")
    for (pos,n) in [(57,4),(1020,8),(1152,4),(1152,5),(1152,6),(1152,7),(1152,8),(1276,8),(1367,4)] {
        autoreleasepool {
            a.clear()
            b.clear()
            _ = submit(encode(base,a,pos,n,1),1)
            _ = submit(encode(name,b,pos,n,1),1)
            validate(pos,n,name)
        }
    }
    print("[M] \(name) bytes=equal including scores, history, padding")
}
for i in 0..<10 {
    autoreleasepool { print("[M] warm=\(i) ms=\(submit(encode(base,a,1152,8,4),4))") }
}
for n in [4,8] {
    for name in trials {
        a.clear()
        b.clear()
        var ab = [Double](), ba = [Double](), controls = [Double](), candidates = [Double]()
        for i in 0..<12 {
            autoreleasepool {
                let x = encode(base,a,1152,n,4), y = encode(name,b,1152,n,4)
                let forward = i%2 == 0
                let first = submit(forward ? x : y,4)
                let second = submit(forward ? y : x,4)
                let (old,new) = forward ? (first,second) : (second,first)
                if forward { ab.append(old-new) } else { ba.append(old-new) }
                controls.append(old)
                candidates.append(new)
                print("[M] n=\(n) trial=\(name) pair=\(i) order=\(forward ? "AB" : "BA") ms_saved=\(old-new)")
            }
        }
        validate(1152,n,name)
        let pass = min(median(ab),median(ba)) >= 0.5
        print("[M] n=\(n) trial=\(name) base_ms=\(median(controls)) test_ms=\(median(candidates)) AB_ms=\(median(ab)) BA_ms=\(median(ba)) pooled_ms=\(median(ab+ba)) result=\(pass ? "KEEP" : "KILL")")
    }
}
print("[M] gpu_s=\(used)")
