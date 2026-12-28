import Foundation
import Metal

setbuf(stdout,nil)
let device=MTLCreateSystemDefaultDevice()!, queue=device.makeCommandQueue()!
let stock=try device.makeLibrary(URL:URL(fileURLWithPath:"engine/build-instruct/ix.metallib"))
let folder=URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
let trial=try device.makeLibrary(URL:folder.appendingPathComponent("plan.metallib"))
let pipes=try ["route_chunk","plan_experts","plan_short","route_short"].map { name in
    let lib=name.hasSuffix("short") ? trial:stock
    let pipe=try device.makeComputePipelineState(function:lib.makeFunction(name:name)!)
    precondition(pipe.threadExecutionWidth==32 && pipe.maxTotalThreadsPerThreadgroup >= 256)
    return pipe
}
let stride=256, visits=48, tileWords=(3*128+(256*8+128*7)/16)*18
let elements=8*stride, tileBase=elements, gridBase=tileBase+tileWords
let slab=(gridBase+12+63)/64*64
func buffer(_ words:Int) -> MTLBuffer {
    device.makeBuffer(length:words*4,options:.storageModeShared)!
}
let inputs=buffer(visits*elements), bias=buffer(128), reference=buffer(visits*slab), candidate=buffer(visits*slab)
memset(bias.contents(),0,bias.length)
let z=inputs.contents().bindMemory(to:Float.self,capacity:visits*elements)
typealias Enc=MTLComputeCommandEncoder
func dispatch(_ e:Enc,_ x:Int,_ y:Int,_ threads:Int) {
    e.dispatchThreadgroups(MTLSize(width:x,height:y,depth:1),threadsPerThreadgroup:MTLSize(width:threads,height:1,depth:1))
}
enum Mode:String { case route, original, short, fused, oldPlan, newPlan }
func encode(_ mode:Mode,_ n:Int,_ output:MTLBuffer,_ reps:Int) -> MTLCommandBuffer {
    let cb=queue.makeCommandBuffer()!
    let pass=MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e=cb.makeComputeCommandEncoder(descriptor:pass)!
    var a=SIMD2<UInt32>(UInt32(n),UInt32(stride)), s=UInt32(stride)
    for i in 0..<reps {
        let v=i%visits, off=v*slab*4
        if mode == .route || mode == .original || mode == .short || mode == .fused {
            e.setComputePipelineState(pipes[mode == .fused ? 3:0])
            e.setBuffer(inputs,offset:v*elements*4,index:0)
            e.setBuffer(bias,offset:0,index:1)
            e.setBuffer(output,offset:off,index:2)
            e.setBuffer(output,offset:off+64,index:3)
            if mode == .fused {
                e.setBuffer(output,offset:off+tileBase*4,index:4)
                e.setBuffer(output,offset:off+gridBase*4,index:5)
                e.setBytes(&a,length:8,index:6)
                dispatch(e,1,1,max(128,n*32))
            } else {
                e.setBytes(&s,length:4,index:4)
                dispatch(e,1,n,32)
            }
            e.memoryBarrier(scope:.buffers)
        }
        if mode != .route && mode != .fused {
            e.setComputePipelineState(pipes[mode == .short || mode == .newPlan ? 2:1])
            e.setBuffer(output,offset:off,index:0)
            e.setBuffer(output,offset:off+tileBase*4,index:1)
            e.setBuffer(output,offset:off+gridBase*4,index:2)
            e.setBytes(&a,length:8,index:3)
            dispatch(e,1,1,128)
            e.memoryBarrier(scope:.buffers)
        }
    }
    e.endEncoding()
    return cb
}
var time=0.0
func submit(_ cb:MTLCommandBuffer) -> Double {
    guard time < 900 else { print("[M] GPU budget stop \(time) ms"); exit(2) }
    cb.commit()
    cb.waitUntilCompleted()
    if let err=cb.error { fatalError("\(err)") }
    let ms=(cb.gpuEndTime-cb.gpuStartTime)*1000
    time+=ms
    precondition(ms>0 && time<1000)
    return ms
}
func routes(_ width:Int) throws -> [[Int]] {
    let path="probes/megakernel/ix-metal/routes\(width).txt"
    let r=try String(contentsOfFile:path,encoding:.utf8).split(separator:"\n").map {
        $0.split(separator:",").map { Int($0)! }
    }
    precondition(r.count==visits && r.allSatisfy{$0.count==8*width})
    return r
}
let r4=try routes(4), r8=try routes(8)
var seed:UInt32=286
func random(_ bound:Int) -> Int {
    seed = seed &* 1664525 &+ 1013904223
    return Int(seed>>8)%bound
}
func fill(_ n:Int,_ kind:String) -> [[Int]] {
    var all=[[Int]]()
    for v in 0..<visits {
        var items=[Int]()
        for t in 0..<n {
            var row=[Int]()
            switch kind {
            case "real": row=Array((n==4 ? r4:r8)[v][8*t..<8*t+8])
            case "shared": row=(0..<8).map { (v+($0+t)%8)%128 }
            case "unique": row=(0..<8).map { (v+8*t+$0)%128 }
            case "tie": row=Array(0..<8)
            default:
                let range=8+random(121)
                while row.count<8 {
                    let id=random(range)
                    if !row.contains(id) { row.append(id) }
                }
            }
            let first=v*elements+t*stride
            for j in 0..<128 { z[first+j] = kind == "tie" ? 0 : -10 }
            if kind != "tie" {
                for j in 0..<8 { z[first+row[j]] = Float(4-j) }
            }
            items+=row
        }
        all.append(items)
    }
    return all
}
func equal(_ label:String) {
    if memcmp(reference.contents(),candidate.contents(),reference.length) != 0 {
        let a=reference.contents().assumingMemoryBound(to:UInt32.self)
        let b=candidate.contents().assumingMemoryBound(to:UInt32.self)
        for i in 0..<(reference.length/4) where a[i] != b[i] {
            fatalError("\(label) visit=\(i/slab) word=\(i%slab) got=\(b[i]) want=\(a[i])")
        }
    }
}
func validate(_ n:Int,_ kind:String) {
    let rows=fill(n,kind)
    memset(reference.contents(),0xa5,reference.length)
    _=submit(encode(.original,n,reference,visits))
    let ids=reference.contents().assumingMemoryBound(to:UInt32.self)
    for v in 0..<visits {
        for (i,id) in rows[v].enumerated() {
            precondition(ids[v*slab+(i/8)*stride+i%8]==UInt32(id),"route trace mismatch")
        }
    }
    for mode in [Mode.short,.fused] {
        memset(candidate.contents(),0xa5,candidate.length)
        _=submit(encode(mode,n,candidate,visits))
        equal("\(mode) width=\(n) \(kind)")
    }
}
for n in 2...8 {
    for kind in ["real","shared","unique","tie","random","random","random"] { validate(n,kind) }
    print("[M] width=\(n) all recorded or prefix, shared, unique, ties and random: exact")
}
for n in [0,2,4,8] {
    memset(reference.contents(),0xff,reference.length)
    memset(candidate.contents(),0xff,candidate.length)
    _=submit(encode(.oldPlan,n,reference,visits))
    _=submit(encode(.newPlan,n,candidate,visits))
    equal("empty \(n)")
}
print("[M] empty exact, including untouched tiles and every grid word")
func median(_ x:[Double]) -> Double {
    let s=x.sorted()
    return (s[s.count/2]+s[(s.count-1)/2])*0.5
}
let reps=visits*3
let widths=CommandLine.arguments.count>1 ? [Int(CommandLine.arguments[1])!] : [2,4,8]
for n in widths {
    precondition([2,4,8].contains(n))
    validate(n,"real")
    for _ in 0..<5 { _=submit(encode(.original,n,reference,reps)) }
    for (a,b) in [(Mode.original,Mode.short),(.original,.fused),(.oldPlan,.newPlan),(.route,.route)] {
        var old=[Double](),new=[Double](),ab=[Double](),ba=[Double]()
        for i in 0..<12 {
            autoreleasepool {
                let x=encode(a,n,reference,reps), y=encode(b,n,candidate,reps)
                let first=i%2==0
                let t=submit(first ? x:y)*1000/Double(reps)
                let u=submit(first ? y:x)*1000/Double(reps)
                let (lhs,rhs)=first ? (t,u):(u,t)
                old.append(lhs)
                new.append(rhs)
                if first { ab.append(lhs-rhs) } else { ba.append(lhs-rhs) }
                print("[M] width=\(n) a=\(a) b=\(b) pair=\(i) A_us=\(lhs) B_us=\(rhs) saved_us=\(lhs-rhs)")
            }
        }
        equal("timed \(a) \(b)")
        print("[M] result width=\(n) a=\(a) b=\(b) A_us=\(median(old)) B_us=\(median(new)) AB_us=\(median(ab)) BA_us=\(median(ba)) saved_us=\(median(ab+ba))")
    }
}
print("[M] complete exact=pass gpu_ms=\(time)")
