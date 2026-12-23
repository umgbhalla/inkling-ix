// A verification input is one anchor plus candidates, all for the same request.
// Everything compared here replays exactly the same verified history.
import Foundation
import Metal

func now() -> Double { ProcessInfo.processInfo.systemUptime * 1000 }
func ids(_ path: String) -> [Int] {
    try! String(contentsOfFile:path,encoding:.utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
}

@main enum Narrow {
    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil)
        setbuf(stdout,nil)
        let argv = CommandLine.arguments
        precondition(argv.count >= 8, "narrow MODEL FOLDER PROMPT GOLD WIDTHS MODE ROUND [VARIANT ...]")
        let prompt = ids(argv[3]), gold = ids(argv[4]), start = prompt.count
        let widths = argv[5].split(separator:",").map { Int($0)! }
        let mode = argv[6], index = Int(argv[7])!
        let library = URL(fileURLWithPath:argv[2]).appendingPathComponent("ix.metallib").path
        let engine = Engine(model:argv[1],library:library,cap:start+gold.count-1,chunk:min(256,start))
        if let rh = env["IX_RH"] {
            engine.drafter = Drafter(path:rh,rough:env["IX_ROUGH"]!,engine:engine)
        }
        precondition(engine.headAvailable && engine.chunk >= 8 && start <= engine.chunk)
        typealias Pipes = [String:MTLComputePipelineState]
        let group = ["base"] + Array(argv.dropFirst(8))
        var options = ["base":engine.pipes]
        for tag in group.dropFirst() {
            let file = URL(fileURLWithPath:argv[2]).appendingPathComponent(tag + ".metallib")
            let lib = try! engine.device.makeLibrary(URL:file)
            var delta = Pipes()
            for name in lib.functionNames where name == "plan_experts" || name.hasPrefix("expert_") {
                let f = lib.makeFunction(name:name)!
                delta[name] = try! engine.device.makeComputePipelineState(function:f)
            }
            precondition(delta["expert_nvfp4_2"] != nil && delta["expert_nvfp4_4"] != nil)
            options[tag] = delta
        }
        func finish(_ cb: MTLCommandBuffer) {
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else { fatalError("failed command \(String(describing: cb.error))") }
        }
        func picks(_ pos:Int, _ n:Int) -> [Int] {
            let p=engine.generated.contents().assumingMemoryBound(to:UInt32.self)
            return (pos..<pos+n).map { Int(p[$0]) }
        }
        let seed=engine.step(pos:0,prompt:prompt[...],heads:1)
        finish(seed)
        precondition(picks(start-1,1)==[gold[0]])
        print("setup",engine.device.name,start,engine.cap,engine.drafter != nil,index,mode)
        // Each timed block overwrites these positions, never the preceding three.
        // No future rows can enter attention. Widths stay inside the undo ring.
        for n in widths {
            precondition((2...8).contains(n))
            let x=Array(gold.prefix(n)), expected=Array(gold[1...n])
            var state="", route=[UInt32](), reference=[String]()
            func perform(_ tag:String, _ rep:Int, _ action:String) {
                autoreleasepool {
                    engine.adopt(options[tag]!)
                    engine.exactUsers = tag == "classes" || tag == "combined"
                    var visitKeys = [String]()
                    if action == "layers" {
                        engine.onVisit = { [unowned engine] visit,_ in
                            precondition(visit == visitKeys.count)
                            visitKeys.append(engine.expertState(n))
                        }
                    } else if action == "routes" {
                        route.removeAll(keepingCapacity:true)
                        engine.onVisit = { [unowned engine] _,_ in route += engine.routes(n) }
                    }
                    if action=="profile" { engine.profile = Profile(engine.device) }
                    let tick=now()
                    let cb:MTLCommandBuffer
                    if engine.onVisit != nil { cb=engine.step(pos:start,prompt:x[...],heads:n) }
                    else { cb=engine.prepare(pos:start,count:n).fill(x) }
                    let ready=now()
                    finish(cb)
                    let end=now()
                    engine.onVisit=nil
                    let p=picks(start,n)
                    if p != expected {
                        print("mismatch",tag,n,rep,"ids",p,expected)
                        exit(3)
                    }
                    if action=="layers" {
                        precondition(visitKeys.count==48)
                        if tag=="base" { reference=visitKeys }
                        for (i,key) in visitKeys.enumerated() {
                            print("layer",n,tag,i,key)
                            if key != reference[i] { print("mismatch",tag,n,"layer",i); exit(5) }
                        }
                    }
                    if action=="profile" {
                        print("profile",tag,n)
                        engine.profile!.report()
                        engine.profile=nil
                    }
                    if action=="routes" {
                        precondition(route.count==48*n*8)
                        for visit in 0..<48 {
                            let first=visit*n*8
                            print("route",n,visit,route[first..<first+n*8].map(String.init).joined(separator:","))
                        }
                    }
                    if action != "timed" {
                        let key=engine.state(n,start)
                        if state.isEmpty { state=key }
                        print("state",n,tag,action,key,p.map(String.init).joined(separator:","))
                        if state != key { print("mismatch",tag,n,"state",key,state); exit(4) }
                    } else {
                        let gpu=(cb.gpuEndTime-cb.gpuStartTime)*1000
                        precondition(gpu>0)
                        print("time",n,tag,rep,end-tick,gpu,ready-tick)
                    }
                }
            }
            perform("base",-1,"warm")
            if mode=="layers" {
                for tag in group { perform(tag,0,"layers") }
                continue
            }
            if mode=="profile" {
                perform("base",0,"profile")
                perform("base",0,"routes")
                continue
            }
            precondition(mode == "ab")
            for tag in group.dropFirst() { perform(tag,-1,"warm") }
            let reps=Int(env["IX_REPS"] ?? "3")!
            for j in 0..<reps {
                let k=(index*reps+j)%group.count
                var order=Array(group[k...]) + Array(group.prefix(k))
                if index % 2 == 1 { order.reverse() }
                for tag in order { perform(tag,j,"timed") }
            }
            for tag in group.reversed() { perform(tag,reps,"audit") }
        }
        print("finished")
    }
}
