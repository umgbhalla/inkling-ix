import Foundation
import Metal
setbuf(stdout,nil)
let gpu = MTLCreateSystemDefaultDevice()!
let queue = gpu.makeCommandQueue()!
let folder = URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
let lib = try gpu.makeLibrary(URL:folder.appendingPathComponent("matrix.metallib"))
let names = ["attention_chunk","attention_b2","attention_all","save_history","kv_store","query_chunk"]
let pipes = try Dictionary(uniqueKeysWithValues:names.map {
    ($0,try gpu.makeComputePipelineState(function:lib.makeFunction(name:$0)!))
})
precondition(pipes["query_chunk"]!.maxTotalThreadsPerThreadgroup >= 512)
let cap = 1536, stride = 431424, visits = 6, h = 2304, record = 68096
let cacheBytes = cap*2048, ringBytes = 32*h*4
let maxGlobal = 32768
let cacheSize = 5*cacheBytes + maxGlobal*2048
precondition(record*visits <= stride)
typealias Ref = (MTLBuffer,Int)
func allocate(_ n: Int) -> MTLBuffer { gpu.makeBuffer(length:n,options:.storageModeShared)! }
var seed: UInt32 = 87
func sample() -> UInt16 {
    seed = seed &* 1664525 &+ 1013904223
    return UInt16((Float(Int32(bitPattern:seed)) * 0x1p-31).bitPattern >> 16)
}
let inputs = allocate(8*stride*4), weights = allocate(32768*2*visits)
let ip = inputs.contents().bindMemory(to:UInt32.self,capacity:inputs.length/4)
for i in 0..<(inputs.length/4) { ip[i] = UInt32(sample())<<16 }
let wp = weights.contents().bindMemory(to:UInt16.self,capacity:weights.length/2)
for i in 0..<(weights.length/2) { wp[i] = sample() }

struct State {
    let k = allocate(cacheSize), v = allocate(cacheSize)
    let hist = allocate(2*visits*ringBytes), result = allocate(8*stride*4)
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
        memcpy(dst.contents(),src.contents(),min(src.length,visits*cacheBytes))
    }
    memset(a.result.contents(),0xff,a.result.length)
    memset(b.result.contents(),0xee,b.result.length)
}
struct B2 { var pos, stride, cap, window, tokens: UInt32 }
struct All { var pos, first, cap, dynamic: UInt32; var tau: Float }
enum Mode { case chunk, matrix, fused, preparedMatrix }
func command(_ state:State,_ mode:Mode,_ pos:Int,_ n:Int,_ reps:Int, offset:Int=0) -> MTLCommandBuffer {
    precondition(pos+n<=maxGlobal && n+offset<=8 && (pos+n<=cap || mode == .preparedMatrix))
    let cb=queue.makeCommandBuffer()!
    let pass=MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e=cb.makeComputeCommandEncoder(descriptor:pass)!
    func launch<T>(_ name:String,_ refs:[Ref],_ args:T,_ count:Int,_ width:Int) {
        e.setComputePipelineState(pipes[name]!)
        for (i,r) in refs.enumerated() { e.setBuffer(r.0,offset:r.1,index:i) }
        var arg=args
        withUnsafeBytes(of:&arg) { e.setBytes($0.baseAddress!,length:$0.count,index:refs.count) }
        e.dispatchThreadgroups(MTLSize(width:count,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:width,height:1,depth:1))
    }
    for _ in 0..<reps {
        for i in 0..<visits {
            let global = i==5, dyn:UInt32 = global ? 1 : 0, window:UInt32 = global ? 0 : 1024
            let p=UInt32(pos), s=UInt32(stride), c=UInt32(cap), tokens=UInt32(n)
            let start = i*record + offset*stride
            func x(_ f:Int) -> Ref { (inputs,(start+f)*4) }
            func y(_ f:Int) -> Ref { (state.result,(start+f)*4) }
            func w(_ f:Int) -> Ref { (weights,(32768*i+f)*2) }
            let k:Ref = (state.k,i*cacheBytes), v:Ref = (state.v,i*cacheBytes)
            let kh:Ref = (state.hist,2*i*ringBytes), vh:Ref = (state.hist,(2*i+1)*ringBytes)
            let kv = [x(0),x(1024),kh,vh,w(0),w(4096),x(2048),x(2080),k,v]
            let query = [x(2112),x(5184),w(8192),w(11264),w(11648)]
            let sink=x(5568), gate=x(5632), out=y(0), q=y(3072), bias=y(6144), scores=y(30720)
            func tauAt(_ t:Int) -> Float {
                global ? 1 + 0.1 * log(max(Float(pos+t+1)/8192,1)) : 0
            }
            let tau = tauAt(0)
            if mode == .fused {
                precondition(n==1)
                let cfg=All(pos:p,first:global ? 0 : UInt32(max(0,pos+1-1024)),cap:c,dynamic:dyn,tau:tau)
                launch("attention_all",kv+query+[sink,gate,out,q,scores],cfg,24,256)
            } else {
                if mode == .preparedMatrix {
                    launch("kv_store",kv,(p,dyn,s),8*n,128)
                    let scales=(0..<n).map(tauAt)
                    scales.withUnsafeBytes { e.setBytes($0.baseAddress!,length:$0.count,index:8) }
                    launch("query_chunk",query+[q,bias],SIMD2(p,s),24*n,512)
                    e.memoryBarrier(scope:.buffers)
                }
                launch("save_history",[x(0),kh],SIMD4(p,s,tokens,1024),4*n,256)
                launch("save_history",[x(1024),vh],SIMD4(p,s,tokens,1024),4*n,256)
                let refs = [q,k,v,bias,sink,gate,scores,out]
                if mode == .chunk {
                    launch("attention_chunk",refs,SIMD4(p,s,c,window),24*n,256)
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
        fatalError("[M] mismatch \(field) at byte \(off+j)")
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
func crossWidth(_ pos:Int,_ n:Int) {
    reset()
    stale(pos,n)
    submit(command(a,.preparedMatrix,pos,n,1))
    for t in 0..<n {
        submit(command(b,.preparedMatrix,pos+t,1,1,offset:t))
        for i in 0..<visits {
            let start=(t*stride+i*record)*4
            same(a.result,b.result,start,6144*4,"attention and q")
            let values=(a.result.contents()+start).assumingMemoryBound(to:Float.self)
            precondition(UnsafeBufferPointer(start:values,count:3072).allSatisfy { $0.isFinite })
            for head in 0..<24 {
                same(a.result,b.result,start+(6144+head*1024)*4,min(pos+t+1,1024)*4,"bias")
            }
            let row=i==5 ? pos+t : (pos+t)%1280
            same(a.k,b.k,i*cacheBytes+row*2048,2048,"K")
            same(a.v,b.v,i*cacheBytes+row*2048,2048,"V")
        }
    }
    same(a.hist,b.hist,0,a.hist.length,"conv history")
    print("[M] width=\(n) pos=\(pos) all_tokens_equal stale_future_checked")
}
func median(_ xs:[Double]) -> Double {
    let s=xs.sorted()
    return (s[(s.count-1)/2]+s[s.count/2])/2
}
for pos in [0,1020,1152,1276,1280,1367] {
    for n in 4...8 { autoreleasepool { crossWidth(pos,n) } }
}
for n in [4,8,1] {
    let pos=n==1 ? 1280 : 1152
    let old:Mode=n==1 ? .fused : .chunk
    let new:Mode=n==1 ? .preparedMatrix : .matrix
    reset()
    // Materialize identical Q, KV and biases on both sides before timing.
    submit(command(a,.preparedMatrix,pos,n,1))
    submit(command(b,.preparedMatrix,pos,n,1))
    for i in 0..<8 {
        _ = autoreleasepool { submit(command(i%2==0 ? a:b,i%2==0 ? old:new,pos,n,4),4) }
    }
    var ab=[Double](),ba=[Double](),before=[Double](),after=[Double]()
    for i in 0..<16 {
        autoreleasepool {
            let orig=command(a,old,pos,n,4), trial=command(b,new,pos,n,4)
            let forward=i%2==0
            let x=submit(forward ? orig:trial,4)
            let y=submit(forward ? trial:orig,4)
            let (u,v) = forward ? (x,y):(y,x)
            before.append(u)
            after.append(v)
            if forward { ab.append(u-v) } else { ba.append(u-v) }
            print("[M] width=\(n) pair=\(i) order=\(forward ? "AB":"BA") saved_ms=\(u-v)")
        }
    }
    same(a.hist,b.hist,0,a.hist.length,"timed history")
    var changed=0
    for i in 0..<visits {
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
    let keep=min(median(ab),median(ba)) >= (n==1 ? -1.0:2.0)
    print("[M] width=\(n) pos=\(pos) old_ms=\(median(before)) matrix_ms=\(median(after)) AB_saved_ms=\(median(ab)) BA_saved_ms=\(median(ba)) old_changed=\(changed) result=\(keep ? "KEEP":"KILL")")
}


// High-score case at the actual upper position, with real Instruct bias
// columns. Set normalized K and Q parallel at their clip limits and V
// concentrated in one channel. The adversarial case runs after timing.
func highScores() throws {
    let path=NSHomeDirectory()+"/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
    let file=FileHandle(forReadingAtPath:path)!
    defer { try? file.close() }
    let length=file.readData(ofLength:8).withUnsafeBytes { $0.loadUnaligned(as:UInt64.self) }
    let header=try JSONSerialization.jsonObject(with:file.readData(ofLength:Int(length))) as! [String:Any]
    memset(inputs.contents(),0,inputs.length)
    memset(weights.contents(),0,weights.length)
    memset(a.hist.contents(),0,a.hist.length)
    let one=UInt16(0x3f80)
    for i in 0..<visits {
        let l=i==5 ? 23 : 9
        let tensor=header["model.llm.layers.\(l).attn.rel_logits_proj.proj"] as! [String:Any]
        let start=(tensor["data_offsets"] as! [Int])[0]
        try file.seek(toOffset:length+8+UInt64(start))
        let scale=wp+i*32768
        for j in 8192..<11648 { scale[j]=one }
        let proj=scale+11648
        file.readData(ofLength:32768).copyBytes(to:UnsafeMutableRawBufferPointer(start:proj,count:32768))
        func coeff(_ j:Int) -> Float { Float(bitPattern:UInt32(proj[j])<<16) }
        var peak:Float=0, column=0
        for c in 0..<1024 {
            var ss:Float=0
            for d in 0..<16 { let x=coeff(d*1024+c); ss=ss.addingProduct(x,x) }
            if ss>peak { peak=ss; column=c }
        }
        let rows=i==5 ? maxGlobal : 1280
        let kp=(a.k.contents()+i*cacheBytes).assumingMemoryBound(to:UInt16.self)
        let vp=(a.v.contents()+i*cacheBytes).assumingMemoryBound(to:UInt16.self)
        for j in 0..<(rows*1024) {
            kp[j]=0x4000
            vp[j]=j%128==0 ? 0x4135 : 0
        }
        for t in 0..<8 {
            let p=ip+t*stride+i*record
            for j in 0..<1024 {
                p[j]=Float(8).bitPattern
                p[1024+j]=j%128==0 ? Float(6).bitPattern : 0
            }
            for j in 0..<3072 { p[2112+j]=Float(4).bitPattern }
            for j in 0..<384 { p[5184+j]=(coeff((j%16)*1024+column)*8).bitPattern }
        }
        if i==0 || i==5 { print("[M] stress_layer=\(l) max_column=\(column) norm=\(sqrt(peak))") }
    }
    memcpy(b.k.contents(),a.k.contents(),a.k.length)
    memcpy(b.v.contents(),a.v.contents(),a.v.length)
    for n in 4...8 {
        crossWidth(maxGlobal-n,n)
        let p=a.result.contents().assumingMemoryBound(to:Float.self)
        for visit in [0,5] {
            let start=(n-1)*stride+visit*record
            let q=p[start+3072]
            let mx=UnsafeBufferPointer(start:p+start+6144,count:1024).max()!
            let score=q*2*sqrt(Float(128))+mx
            print("[M] stress_n=\(n) visit=\(visit) q=\(q) max_bias=\(mx) peak_score=\(score) first_value=\(p[start])")
        }
    }
}
try highScores()
print("[M] gpu_s=\(used)")
