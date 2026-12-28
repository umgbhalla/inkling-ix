import Foundation
import Metal

setbuf(stdout, nil)
let args = CommandLine.arguments
precondition(args.count == 3, "light visit-number real|lab|cause")
let v = Int(args[1])!, run = args[2]
precondition([8,20,44].contains(v) && ["real","lab","cause"].contains(run))
let folder = URL(fileURLWithPath:args[0]).deletingLastPathComponent()
let model = NSHomeDirectory()+"/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let engine = Engine(model:model, library:"engine/build-instruct/ix.metallib", cap:8)
try engine.install(folder.appendingPathComponent("light.metallib"))
engine.stopVisit = v
let seed = engine.device.makeBuffer(length:H*4, options:.storageModeShared)!
let sink = engine.device.makeBuffer(length:32768, options:.storageModeShared)!
var used = 0.0
func submit(_ cb: MTLCommandBuffer) -> Double {
    guard used < 900_000 else {
        print("[M] stopped before budget gpu_us=\(used)")
        exit(2)
    }
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { fatalError("GPU \(error)") }
    let us = (cb.gpuEndTime-cb.gpuStartTime)*1e6
    precondition(us > 0)
    used += us
    precondition(used <= 1_000_000)
    return us
}
func command(_ suite:String, _ variant:String, _ reps:Int) -> MTLCommandBuffer {
    engine.replay(suite, variant, reps, seed, sink)
}
let token = try String(contentsOfFile:"engine/tests/data/prompt.ids", encoding:.utf8)
    .split(whereSeparator:\.isWhitespace).first!
engine.setToken(Int(token)!)
_ = submit(engine.step(pos:0, head:false))
_ = submit(command("visit","base",1))
let scratch = engine.scratch
memcpy(engine.frozen.contents(),scratch.contents(),scratch.length)
memcpy(seed.contents(),scratch.contents()+engine.at("R",7*H).1,H*4)
let expected = [engine.keys,engine.values,engine.history].map { Data(bytes:$0.contents(),count:$0.length) }
func verify(_ name:String) {
    if memcmp(scratch.contents(),engine.frozen.contents(),scratch.length) != 0 {
        let got = scratch.contents().assumingMemoryBound(to:UInt32.self)
        let want = engine.frozen.contents().assumingMemoryBound(to:UInt32.self)
        for i in 0..<(scratch.length/4) where got[i] != want[i] {
            fatalError("scratch mismatch \(name) word=\(i) got=\(got[i]) want=\(want[i])")
        }
    }
    for (b,w) in zip([engine.keys,engine.values,engine.history],expected) {
        w.withUnsafeBytes { precondition(memcmp(b.contents(),$0.baseAddress!,b.length)==0,"state \(name)") }
    }
}
for (name, floats) in [("act",9216),("actq",9216),("h13",8*H),("rows",8*H),("moe_x",H)] {
    let x = engine.floats(name,floats)
    precondition(x.allSatisfy { $0.isFinite } && x.contains { $0 != 0 },name)
}
func poison(_ name:String) {
    memset(scratch.contents()+engine.at(name).1,0xff,9216*4)
}
let fixes = engine.nv ? [] : ["mxWide","mxSIMD"]
let variants = run == "cause" ? ["batchQuant","batchRes","omitQuant","omitRes"]+fixes :
    ["oldRes","omitRes","oldQuant","omitQuant","resources","narrow","merged"]
for mode in variants {
    if fixes.contains(mode) { poison("actq") }
    if mode == "merged" {
        poison("act")
        poison("actq")
    }
    _ = submit(command("visit",mode,2))
    verify("visit "+mode)
}
let shapes = ["1","2","4","8","16"]
let grids = engine.nv ? ["grid","scale"] : ["grid","scale","mxGrid"]
if run == "lab" {
    for suite in grids {
        for g in shapes {
            poison(suite == "mxGrid" ? "actq" : "act")
            _ = submit(command(suite,g,1))
            verify(suite+g)
        }
    }
    for suite in ["res","quant"] {
        for k in ["alone","fresh","old","heavy","light","neither"] {
            _ = submit(command(suite,k,2))
            verify(suite+k)
        }
    }
}
print("[M] visit=\(v) suite=\(run) layer=\(engine.layer) residual=\(engine.bank == nil ? "attn_res_norm":"attn_res") exact=scratch,history,keys,values")

func median(_ x:[Double]) -> Double {
    let s=x.sorted()
    return (s[(s.count-1)/2]+s[s.count/2])/2
}
func f(_ x:Double) -> String { String(format:"%.4f",x) }
struct Pair {
    var suite, a, b: String
    var count: Int
    var first=[Double](), second=[Double](), ab=[Double](), ba=[Double]()
    init(_ s:String, _ x:String, _ y:String, _ n:Int) {
        suite=s; a=x; b=y; count=n
    }
    mutating func measure(_ i:Int) {
        let aFirst = i.isMultiple(of:2)
        let x=command(suite,a,count), y=command(suite,b,count)
        let t=submit(aFirst ? x:y)/Double(count)
        let u=submit(aFirst ? y:x)/Double(count)
        let (ta,tb)=aFirst ? (t,u):(u,t)
        first.append(ta)
        second.append(tb)
        if aFirst { ab.append(ta-tb) } else { ba.append(ta-tb) }
        print("[M] round=\(i) suite=\(suite) a=\(a) b=\(b) reps=\(count) a_us=\(f(ta)) b_us=\(f(tb)) delta_us=\(f(ta-tb))")
    }
    func report() {
        let all = ab+ba, center=median(all)
        let mad = median(all.map{abs($0-center)})
        print("[M] result=\(suite) a=\(a) b=\(b) n=\(all.count) a_us=\(f(median(first))) b_us=\(f(median(second))) AB_us=\(f(median(ab))) BA_us=\(f(median(ba))) delta_us=\(f(center)) mad_us=\(f(mad))")
    }
}
var pairs = [Pair]()
if run == "real" {
    for name in variants { pairs.append(Pair("visit","base",name,12)) }
} else if run == "cause" {
    for stage in ["Quant","Res"] {
        pairs.append(Pair("visit","base","batch"+stage,12))
        pairs.append(Pair("visit","batch"+stage,"omit"+stage,12))
    }
    for fix in fixes {
        pairs.append(Pair("tail","base",fix,128))
        pairs.append(Pair("visit","base",fix,12))
    }
} else {
    for stage in ["quant","res"] {
        pairs.append(Pair(stage,"plus","control",128))
        pairs.append(Pair(stage,"alone","alone",128))
        pairs.append(Pair(stage,"fresh","old",128))
        pairs.append(Pair(stage,"heavy","light",32))
        pairs.append(Pair(stage,"heavy","neither",32))
        pairs.append(Pair(stage,"light","neither",32))
    }
    for suite in grids {
        for variant in shapes.dropFirst() { pairs.append(Pair(suite,"1",variant,96)) }
    }
    for name in ["narrow","merged"] { pairs.append(Pair("tail","base",name,128)) }
}
// Prime with real visit work. Rotate pair order and reverse the two arms.
// Each command buffer contains one concurrent encoder, never stage counters.
for _ in 0..<3 { _ = submit(command("visit","base",18)) }
var rounds = 0
for round in 0..<10 {
    let begin = used
    for i in pairs.indices {
        let j=(i+round/2)%pairs.count
        autoreleasepool { pairs[j].measure(round) }
    }
    rounds += 1
    verify("round \(round)")
    if rounds % 2 == 0 && used+2.4*(used-begin)>870_000 { break }
}
precondition(rounds >= 4 && rounds%2==0)
for pair in pairs { pair.report() }
print("[M] complete visit=\(v) suite=\(run) pairs=\(rounds) gpu_us=\(f(used)) exact=pass")
