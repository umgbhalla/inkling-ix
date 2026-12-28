import Foundation
import Metal
setbuf(stdout,nil)

let args=CommandLine.arguments
let chunk=args[1]=="mx"
precondition(chunk || args[1]=="res")
let folder=URL(fileURLWithPath:args[0]).deletingLastPathComponent()
let model=NSHomeDirectory()+"/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let e=Engine(model:model, library:"engine/build-instruct/ix.metallib", cap:16, chunk:chunk ? 8:1)
try e.install(folder.appendingPathComponent("wide.metallib"))
let ids=try String(contentsOfFile:"engine/tests/data/prompt.ids",encoding:.utf8)
    .split(whereSeparator:\.isWhitespace).prefix(8).map { Int($0)! }
var gpu=0.0
func submit(_ cb:MTLCommandBuffer) -> Double {
    precondition(gpu<900)
    cb.commit()
    cb.waitUntilCompleted()
    if let err=cb.error { fatalError("\(err)") }
    let elapsed=(cb.gpuEndTime-cb.gpuStartTime)*1000
    gpu+=elapsed
    precondition(elapsed>0 && gpu<=1000)
    return elapsed
}
func bytes(_ b:MTLBuffer) -> Data { Data(bytes:b.contents(),count:b.length) }
func verify(_ b:MTLBuffer,_ d:Data,_ label:String) {
    d.withUnsafeBytes { expected in
        if memcmp(b.contents(),expected.baseAddress!,d.count) != 0 {
            let p=b.contents().assumingMemoryBound(to:UInt32.self)
            for i in 0..<(d.count/4) where p[i] != expected.load(fromByteOffset:i*4,as:UInt32.self) {
                fatalError("\(label) mismatch word=\(i) residualIndex=\(i/(3*H))")
            }
        }
    }
}
func median(_ x:[Double]) -> Double {
    let s=x.sorted()
    return 0.5*(s[s.count/2]+s[(s.count-1)/2])
}
func compare(_ name:String,_ count:Int,_ rounds:Int,_ build:(Bool)->MTLCommandBuffer) {
    var ab=[Double](),ba=[Double](),old=[Double](),new=[Double]()
    for i in 0..<rounds {
        autoreleasepool {
            let a=build(false), b=build(true)
            let first=i%2==0
            let x=submit(first ? a:b)*1000/Double(count)
            let y=submit(first ? b:a)*1000/Double(count)
            let (u,v)=first ? (x,y):(y,x)
            if first { ab.append(u-v) } else { ba.append(u-v) }
            old.append(u)
            new.append(v)
            print("[M] test=\(name) i=\(i) A_us=\(u) B_us=\(v) delta_us=\(u-v)")
        }
    }
    print("[M] summary=\(name) stock_us=\(median(old)) candidate_us=\(median(new)) AB_us=\(median(ab)) BA_us=\(median(ba)) saved_us=\(median(ab+ba))")
}
if chunk {
    let cb=e.step(pos:0,prompt:ids[...],heads:0)
    _=submit(cb)
    let golden=bytes(e.scratch)
    for down in [false,true] {
        for simd in [false,true] {
            e.poisonMX(down)
            _=submit(e.mxTrial(simd,down:down,count:1))
            verify(e.scratch,golden,"MX \(down) \(simd)")
        }
    }
    print("[M] MX8 last coda xq and actq, full scratch matches stock")
    for _ in 0..<2 { _=submit(e.mxTrial(false,down:true,count:512)) }
    for down in [true,false] {
        compare(down ? "down":"input",256,16) { e.mxTrial($0,down:down,count:256) }
        verify(e.scratch,golden,"MX timing")
    }
} else {
    _=submit(e.trial("plan",tokenID:ids[0]))
    let state=[e.scratch,e.keys,e.values,e.history]
    let trace=e.device.makeBuffer(length:96*3*H*4,options:.storageModeShared)!
    for id in ids.prefix(3) {
        e.audit=trace
        memset(trace.contents(),0xff,trace.length)
        _=submit(e.trial("stock",tokenID:id))
        let reference=bytes(trace), buffers=state.map(bytes)
        memset(trace.contents(),0xff,trace.length)
        memset(e.scores.contents(),0xff,e.scores.length)
        _=submit(e.trial("wide",tokenID:id))
        verify(trace,reference,"all residual outputs")
        for (i,b) in state.enumerated() { verify(b,buffers[i],"state \(i)") }
        print("[M] token=\(id) eligible=\(e.cursor) output=exact scratch=exact KV=exact history=exact")
    }
    e.audit=nil
    _=submit(e.trial("stock",tokenID:ids[0]))
    let golden=state.map(bytes)
    _=submit(e.trial("wide",tokenID:ids[0]))
    for (i,b) in state.enumerated() { verify(b,golden[i],"no audit \(i)") }
    compare("all_visits",1,16) { e.trial($0 ? "wide":"stock",tokenID:ids[0]) }
    for (i,b) in state.enumerated() { verify(b,golden[i],"timing \(i)") }
}
print("[M] complete exact=pass gpu_ms=\(gpu)")
