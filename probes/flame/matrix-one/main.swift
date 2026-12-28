import Foundation
import Metal
setbuf(stdout,nil)
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let folder = URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
let lib = try gpu.makeLibrary(URL:folder.appendingPathComponent("matrix.metallib"))
let mode = CommandLine.arguments[1]
precondition(["proof","short","prompt"].contains(mode))
let variant = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "original"
precondition(["original", "scalar", "mma"].contains(variant))
let teamNames = lib.functionNames.filter { $0.hasPrefix(variant + "_") }
if variant != "original" { precondition(teamNames.count == 8) }
let names = teamNames + ["attention_ungated","attention_ungated_wide","attention_chunk_compact","matrix_all","matrix_ungated","apply_gate","attention_chunk","attention_b2","attention_all","save_history","kv_store","query_chunk"]
let pipes = try Dictionary(uniqueKeysWithValues:names.map {
    ($0,try gpu.makeComputePipelineState(function:lib.makeFunction(name:$0)!))
})
precondition(pipes["query_chunk"]!.maxTotalThreadsPerThreadgroup >= 512)
for name in ["matrix_all", "matrix_ungated", "attention_ungated_wide"] {
    let p = pipes[name]!
    print("[M] kernel=\(name) max_threads=\(p.maxTotalThreadsPerThreadgroup) shared=\(p.staticThreadgroupMemoryLength)")
    precondition(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 1024)
}
for name in teamNames {
    let p = pipes[name]!
    print("[M] kernel=\(name) max_threads=\(p.maxTotalThreadsPerThreadgroup) shared=\(p.staticThreadgroupMemoryLength)")
    precondition(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= (name.hasSuffix("32") ? 1024 : 256))
}
let cap = 1536, visits = 6, h = 2304, record = 30720 + 24 * cap
let slots = mode == "prompt" ? 256 : 8
let stride = (mode == "prompt" ? 2 : visits) * record
func slot(_ i: Int) -> Int { mode == "prompt" ? (i == 5 ? 1 : 0) : i }
let cacheBytes = cap*2048, ringBytes = 32*h*4
let maxGlobal = 4112
let cacheSize = 5*cacheBytes + maxGlobal*2048

typealias Ref = (MTLBuffer,Int)
func allocate(_ n: Int) -> MTLBuffer { gpu.makeBuffer(length:n,options:.storageModeShared)! }
var seed: UInt32 = 87
func sample() -> UInt16 {
    seed = seed &* 1664525 &+ 1013904223
    return UInt16((Float(Int32(bitPattern:seed)) * 0x1p-31).bitPattern >> 16)
}
let inputs = allocate(slots*stride*4), weights = allocate(32768*2*visits)
let ip = inputs.contents().bindMemory(to:UInt32.self,capacity:inputs.length/4)
for t in 0..<slots {
    for i in 0..<(stride/record) {
        for j in 0..<8704 { ip[t*stride+i*record+j] = UInt32(sample())<<16 }
    }
}
let wp = weights.contents().bindMemory(to:UInt16.self,capacity:weights.length/2)
for i in 0..<(weights.length/2) { wp[i] = sample() }

struct State {
    let k = allocate(cacheSize), v = allocate(cacheSize)
    let hist = allocate(2*visits*ringBytes), result = allocate(slots*stride*4)
}
let a = State(), b = State()
for buf in [a.k,a.v] {
    let p = buf.contents().bindMemory(to:UInt16.self,capacity:buf.length/2)
    for i in 0..<(buf.length/2) { p[i] = sample() }
}
let hp = a.hist.contents().bindMemory(to:UInt32.self,capacity:a.hist.length/4)
for i in 0..<(a.hist.length/4) { hp[i] = UInt32(sample())<<16 }
func reset() {
    for (src,dst) in [(a.k,b.k),(a.v,b.v),(a.hist,b.hist)] {
        memcpy(dst.contents(),src.contents(),src.length)
    }
    memset(a.result.contents(),0xff,a.result.length)
    memset(b.result.contents(),0xee,b.result.length)
}
struct B2 { var pos, stride, cap, window, tokens: UInt32 }
struct All { var pos, first, cap, dynamic: UInt32; var tau: Float }
enum Mode { case chunk, matrix, stock, one, gated, late, preparedMatrix }
func command(_ state:State,_ mode:Mode,_ pos:Int,_ n:Int,_ reps:Int, offset:Int=0) -> MTLCommandBuffer {
    precondition(pos+n<=maxGlobal && n+offset<=slots && (pos+n<=cap || mode == .preparedMatrix || mode == .gated || mode == .late))
    let cb=queue.makeCommandBuffer()!
    let pass=MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e=cb.makeComputeCommandEncoder(descriptor:pass)!
    func launch<T>(_ name:String,_ refs:[Ref],_ args:T,_ count:Int,_ width:Int) {
        e.setComputePipelineState(pipes[name]!)
        for (i,r) in refs.enumerated() { e.setBuffer(r.0,offset:r.1,index:i) }
        var arg=args
        if name != "apply_gate" { withUnsafeBytes(of:&arg) { e.setBytes($0.baseAddress!,length:$0.count,index:refs.count) } }
        e.dispatchThreadgroups(MTLSize(width:count,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
    }
    for _ in 0..<reps {
        for i in 0..<visits {
            let global = i==5, dyn:UInt32 = global ? 1 : 0, window:UInt32 = global ? 0 : 1024
            let p=UInt32(pos), s=UInt32(stride), c=UInt32(max(cap,pos+n)), tokens=UInt32(n)
            let start = slot(i)*record + offset*stride
            func x(_ f:Int) -> Ref { (inputs,(start+f)*4) }
            func y(_ f:Int) -> Ref { (state.result,(start+f)*4) }
            func w(_ f:Int) -> Ref { (weights,(32768*slot(i)+f)*2) }
            let k:Ref = (state.k,i*cacheBytes), v:Ref = (state.v,i*cacheBytes)
            let kh:Ref = (state.hist,2*i*ringBytes), vh:Ref = (state.hist,(2*i+1)*ringBytes)
            let kv = [x(0),x(1024),kh,vh,w(0),w(4096),x(2048),x(2080),k,v]
            let query = [x(2112),x(5184),w(8192),w(11264),w(11648)]
            let sink=x(5568), gate=x(5632), out=y(0), q=y(3072), bias=y(6144), scores=y(30720)
            func tauAt(_ t:Int) -> Float {
                global ? 1 + 0.1 * log(max(Float(pos+t+1)/8192,1)) : 0
            }
            let tau = tauAt(0)
            if [.stock,.one,.gated,.late].contains(mode) {
                precondition(n==1)
                let cfg=All(pos:p,first:global ? 0 : UInt32(max(0,pos+1-1024)),cap:c,dynamic:dyn,tau:tau)
                let wide = pos + 1 >= 128
                let stock = wide ? "attention_ungated_wide" : "attention_ungated"
                let path = mode == .gated ? "all" : "ungated"
                let area = global ? "global" : "local"
                let candidate = variant == "original" ? "matrix_" + path
                    : variant + "_" + path + "_" + area + (wide ? "32" : "8")
                let kernel = mode == .stock ? stock : candidate
                launch(kernel,kv+query+[sink,gate,out,q,scores],cfg,24,(mode == .stock || variant != "original") && !wide ? 256 : 1024)
                if mode == .late {
                    e.memoryBarrier(scope:.buffers)
                    launch("apply_gate",[out,gate],Optional<UInt32>.none,24,32)
                }
            } else {
                if mode == .preparedMatrix {
                    launch("kv_store",kv,(p,dyn,s),8*n,128)
                    let scales=(0..<n).map(tauAt)
                    scales.withUnsafeBytes { e.setBytes($0.baseAddress!,length:$0.count,index:8) }
                    launch("query_chunk",query+[q,bias],SIMD2(p,s),24*n,512)
                    e.memoryBarrier(scope:.buffers)
                }
                launch("save_history",[x(0),kh],SIMD4(p,s,tokens,1024),4*(n <= 29 ? n : 4),256)
                launch("save_history",[x(1024),vh],SIMD4(p,s,tokens,1024),4*(n <= 29 ? n : 4),256)
                let refs = [q,k,v,bias,sink,gate,scores,out]
                if mode == .chunk {
                    let compact = n >= 128
                    launch(compact ? "attention_chunk_compact" : "attention_chunk",refs,SIMD4(p,s,c,window),(compact ? 8 : 24)*n,256)
                } else {
                    launch("attention_b2",refs,B2(pos:p,stride:s,cap:c,window:window,tokens:tokens),8*((3*n+7)/8),256)
                }
            }
            e.memoryBarrier(scope:.buffers)
        }
    }
    e.endEncoding()
    return cb
}
var used = 0.0
@discardableResult func submit(_ cb:MTLCommandBuffer,_ reps:Int=1) -> Double {
    precondition(used<1.5,"GPU budget")
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU error \(String(describing:cb.error))") }
    let dt=cb.gpuEndTime-cb.gpuStartTime
    precondition(dt>0 && dt<0.5)
    used+=dt
    return dt*1000*48/Double(visits*reps)
}
func same(_ x:MTLBuffer,_ y:MTLBuffer,_ off:Int,_ size:Int,_ field:String) {
    let p=x.contents()+off, q=y.contents()+off
    if memcmp(p,q,size) != 0 {
        let j=(0..<size).first { p.load(fromByteOffset:$0,as:UInt8.self) != q.load(fromByteOffset:$0,as:UInt8.self) }!
        print("[M] mismatch \(field) at byte \(off+j)")
        exit(1)
    }
}
// Give the sequential path different finite bytes in all future rows, including
// the tail of a partially valid matrix tile. Each incoming token replaces its row.
func stale(_ pos:Int,_ n:Int) {
    for i in 0..<visits {
        for j in pos..<min(maxGlobal,pos+n+8) {
            let row = i==5 ? j : j%1280
            for buf in [b.k,b.v] {
                let p = (buf.contents()+i*cacheBytes+row*2048).assumingMemoryBound(to:UInt16.self)
                for c in 0..<1024 { p[c] = c%2==0 ? 0x4040 : 0xc040 }
            }
        }
    }
}
func crossWidth(_ pos:Int,_ n:Int, _ candidate:Mode) {
    print("[M] verifying \(pos) \(candidate)")
    reset()
    stale(pos,n)
    submit(command(a,.preparedMatrix,pos,n,1))
    for t in 0..<n {
        submit(command(b,candidate,pos+t,1,1,offset:t))
        for i in 0..<visits {
            let start=(t*stride+slot(i)*record)*4
            same(a.result,b.result,start,6144*4,"attention and q")
            let values=(a.result.contents()+start).assumingMemoryBound(to:Float.self)
            precondition(UnsafeBufferPointer(start:values,count:3072).allSatisfy { $0.isFinite })
            let row=i==5 ? pos+t : (pos+t)%1280
            same(a.k,b.k,i*cacheBytes+row*2048,2048,"K")
            same(a.v,b.v,i*cacheBytes+row*2048,2048,"V")
        }
    }
    same(a.hist,b.hist,0,a.hist.length,"conv history")
    print("[M] width=\(n) pos=\(pos) path=\(candidate) all_tokens_equal stale_future_checked")
}
func median(_ xs:[Double]) -> Double {
    let s=xs.sorted()
    return (s[(s.count-1)/2]+s[s.count/2])/2
}
func benchmark(_ pos:Int, _ n:Int) {
    let old:Mode=n==1 ? .stock : .chunk
    let new:Mode=n==1 ? .one : .matrix
    let reps = n==256 ? 1 : 4
    reset()
    submit(command(a,.preparedMatrix,pos,n,1))
    submit(command(b,.preparedMatrix,pos,n,1))
    for i in 0..<4 {
        _ = autoreleasepool { submit(command(i%2==0 ? a:b,i%2==0 ? old:new,pos,n,reps),reps) }
    }
    var ab=[Double](),ba=[Double](),before=[Double](),after=[Double]()
    for i in 0..<16 {
        autoreleasepool {
            let orig=command(a,old,pos,n,reps), trial=command(b,new,pos,n,reps)
            let forward=i%2==0
            let x=submit(forward ? orig:trial,reps)
            let y=submit(forward ? trial:orig,reps)
            let (u,v) = forward ? (x,y):(y,x)
            before.append(u)
            after.append(v)
            if forward { ab.append(u-v) } else { ba.append(u-v) }
            print("[M] width=\(n) pos=\(pos) pair=\(i) order=\(forward ? "AB":"BA") saved_ms=\(u-v)")
        }
    }
    same(a.hist,b.hist,0,a.hist.length,"timed history")
    same(a.k,b.k,0,a.k.length,"timed K")
    same(a.v,b.v,0,a.v.length,"timed V")
    var changed=0
    for i in 0..<(stride/record) {
        for t in 0..<n {
            let start=(i*record+t*stride)*4
            let x=(a.result.contents()+start).assumingMemoryBound(to:Float.self)
            let y=(b.result.contents()+start).assumingMemoryBound(to:Float.self)
            for j in 0..<3072 {
                precondition(x[j].isFinite && y[j].isFinite)
                if x[j].bitPattern != y[j].bitPattern { changed+=1 }
            }
        }
    }
    let verdict = n != 1 ? "REPORT" : min(median(ab),median(ba)) >= -0.10 ? "PASS" : "KILL"
    print("[M] width=\(n) pos=\(pos) old_ms=\(median(before)) matrix_ms=\(median(after)) AB_saved_ms=\(median(ab)) BA_saved_ms=\(median(ba)) old_changed=\(changed) result=\(verdict)")
}

switch mode {
case "proof":
    let positions = [25,1023,1167,1279,1280,4095,4096]
    for pos in (variant == "original" ? positions : [0] + positions) {
        for candidate in [Mode.gated, Mode.late] {
            autoreleasepool { crossWidth(pos,8,candidate) }
        }
    }
    print("[M] B2_MATCH")
case "short":
    benchmark(25,1)
    benchmark(1167,1)
    if variant == "original" { benchmark(1160,8) }
default:
    benchmark(1160,256)
}
print("[M] gpu_s=\(used)")
