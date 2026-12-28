let rowsPerLane = Int(CommandLine.arguments[2])!
precondition([1,2].contains(rowsPerLane))
let routes = width==4 ? loadRoutes(routeFolder+"routes4.txt",width:4)
    : loadRoutes(routeFolder+"routes8.txt",width:8).map { Array($0.prefix(width*8)) }
let check = makeCheck(width:width,routes:routes)
let single = pipe(engineLib,"expert_nvfp4")
let variants = [1,2].map { r in (1...8).map { u in pipe(probeLib,"block_\(r)_\(u)") } }
func allocate(_ n: Int) -> MTLBuffer {
    dev.makeBuffer(length:n,options:.storageModeShared)!
}
func words(_ data:[UInt32]) -> MTLBuffer {
    dev.makeBuffer(bytes:data,length:data.count*4,options:.storageModeShared)!
}
let ids = words(routes.flatMap { $0 })
struct Tasks { let users, count, offset: Int }
var groups = [[Tasks]](), jobs = [UInt32]()
for v in 0..<MAX_VISITS {
    var list = [Tasks]()
    for users in 1...width {
        let start = jobs.count
        for e in check.visits[v].distinct {
            let items = routes[v].indices.filter { routes[v][$0] == e }.map { UInt32($0) }
            if items.count != users { continue }
            jobs += tileList(Int(e),items)
        }
        if jobs.count>start { list.append(Tasks(users:users,count:(jobs.count-start)/TILE_WORDS,offset:start*4)) }
    }
    precondition(list.reduce(0){$0+$1.count} == check.visits[v].distinct.count)
    precondition(list.reduce(0){$0+$1.count*$1.users} == width*8)
    groups.append(list)
}
let jobBuffer = words(jobs)
let xcodes = allocate(arenaBytes*8/2), scales = allocate(arenaBytes*8/16), maxima = allocate(72*4)
let xp = xcodes.contents().bindMemory(to:Float16.self,capacity:stride*8)
let sp = scales.contents().bindMemory(to:Float.self,capacity:stride*8/16)
let mp = maxima.contents().bindMemory(to:Float.self,capacity:72)
let source = scratch.contents().bindMemory(to:Float.self,capacity:stride*8)
let magnitudes:[Float] = [0,1,2,3,4,6,8,12]
var seed:UInt32 = 351
func randomWord() -> UInt32 {
    seed = seed &* 1664525 &+ 1013904223
    return seed >> 16
}
// Identical synthetic activations in both formats, with exact binary scales.
// Block inputs follow the four nibble positions of each 16-bit word.
for down in [false,true] {
    let cols = down ? 1152:H
    for item in 0..<(down ? 64:8) {
        let t = down ? item/8:item
        let offset = t*stride + arenaOff[down ? "actq":"xq"]!/4 + (down ? item%8*cols:0)
        let peak = Float(1+item%4)
        mp[(down ? 8:0)+item] = peak
        for b in 0..<(cols/16) {
            let scale = Float(32*(1+Int(randomWord()%8)))
            let at = offset+b*16
            sp[at/16] = scale
            for k in 0..<16 {
                let nibble = Int(randomWord()%16)
                let v = magnitudes[nibble%8]*(nibble>=8 ? -1:1)
                xp[at+k%4*4+k/4] = Float16(v)
                source[at+k] = (v*0.5*scale)*(peak/1536)
            }
        }
    }
}

let output = allocate(arenaBytes*8)
let reference = allocate(arenaBytes*8)
typealias Enc = MTLComputeCommandEncoder
func weightBindings(_ e:Enc,_ layer:Int,_ down:Bool) {
    let name="layers.\(layer).mlp.experts."+(down ? "w2":"w13")+"_weight"
    for (i,s) in ["","_scale","_amax","_outer_scale_denominator"].enumerated() {
        e.setBuffer(weights.buffer,offset:weights.off(name+s),index:i)
    }
    e.setBuffer(fp8,offset:0,index:8)
}
func dispatch(_ e:Enc,_ x:Int,_ y:Int) {
    e.dispatchThreadgroups(MTLSize(width:x,height:y,depth:1),threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
}
func block(_ e:Enc,_ layer:Int,_ jobs:MTLBuffer,_ tasks:[Tasks],_ out:MTLBuffer,_ r:Int) {
    for down in [false,true] {
        let x=arenaOff[down ? "actq":"xq"]!, y=arenaOff[down ? "rows":"h13"]!
        weightBindings(e,layer,down)
        e.setBuffer(xcodes,offset:x/2,index:5)
        e.setBuffer(out,offset:y,index:6)
        e.setBuffer(scales,offset:x/16,index:9)
        e.setBuffer(maxima,offset:down ? 32:0,index:10)
        var a=TileArgs(cols:down ? 1152:UInt32(H),perSlot:down ? 1:0,stride:UInt32(stride))
        e.setBytes(&a,length:12,index:7)
        for task in tasks {
            e.setComputePipelineState(variants[r-1][task.users-1])
            e.setBuffer(jobs,offset:task.offset,index:4)
            dispatch(e,H/(4*r),task.count)
        }
        e.memoryBarrier(scope:.buffers)
    }
}
func oldSingle(_ e:Enc,_ v:Int) {
    for down in [false,true] {
        e.setComputePipelineState(single)
        weightBindings(e,layers44[v],down)
        e.setBuffer(ids,offset:v*32,index:4)
        e.setBuffer(scratch,offset:arenaOff[down ? "actq":"xq"]!,index:5)
        e.setBuffer(scratch,offset:arenaOff[down ? "rows":"h13"]!,index:6)
        var a=SIMD2<UInt32>(down ? 1152:UInt32(H),down ? 1:0)
        e.setBytes(&a,length:8,index:7)
        dispatch(e,H*2,1)
        e.memoryBarrier(scope:.buffers)
    }
}
func command(_ body:(Enc)->Void) -> MTLCommandBuffer {
    let cb=queue.makeCommandBuffer()!
    let pass=MTLComputePassDescriptor()
    pass.dispatchType = .concurrent
    let e=cb.makeComputeCommandEncoder(descriptor:pass)!
    body(e)
    e.endEncoding()
    return cb
}
@discardableResult func submit(_ cb:MTLCommandBuffer) -> Double {
    precondition(totalGPU<GPU_BUDGET_MS-100,"not enough GPU budget for another command")
    cb.commit()
    cb.waitUntilCompleted()
    guard cb.status == .completed else { fatalError("GPU error \(String(describing:cb.error))") }
    let ms=(cb.gpuEndTime-cb.gpuStartTime)*1000
    precondition(ms>0)
    totalGPU+=ms
    return ms
}
func checkCodes() {
    let data=words((0..<16).flatMap { [UInt32](repeating:UInt32($0)*0x11111111,count:2) })
    let result=allocate(32*4)
    let test=pipe(probeLib,"check_codes")
    submit(command { e in
        e.setComputePipelineState(test)
        e.setBuffer(data,offset:0,index:0)
        e.setBuffer(result,offset:0,index:1)
        e.dispatchThreads(MTLSize(width:16,height:1,depth:1),threadsPerThreadgroup:MTLSize(width:16,height:1,depth:1))
    })
    for i in 0..<16 {
        let x=magnitudes[i%8]
        precondition(result.contents().load(fromByteOffset:4*i,as:Float.self)==16*x*x)
    }
}
func validateUsers() {
    // Each token gets a different slot for the same expert. First produce
    // eight singleton jobs, then compare every active row with that oracle.
    let items=(0..<8).map { UInt32($0*8+(7-$0)) }
    let expert=Int(routes[0][0])
    let singles=words(items.flatMap { tileList(expert,[$0]) })
    memset(reference.contents(),0xff,reference.length)
    submit(command { e in block(e,0,singles,[Tasks(users:1,count:8,offset:0)],reference,1) })
    for users in 1...8 {
        let list=Array(items.prefix(users))
        let buf=words(tileList(expert,list))
        for r in [1,2] {
            memset(output.contents(),0xee,output.length)
            submit(command { e in block(e,0,buf,[Tasks(users:users,count:1,offset:0)],output,r) })
            for item in list {
                for name in ["h13","rows"] {
                    let at=Int(item/8)*arenaBytes+arenaOff[name]!+Int(item%8)*H*4
                    let p=reference.contents()+at, q=output.contents()+at
                    precondition(memcmp(p,q,H*4)==0,"user mismatch \(users) \(r) \(item) \(name)")
                    let values=UnsafeBufferPointer(start:p.assumingMemoryBound(to:Float.self),count:H)
                    precondition(values.allSatisfy { $0.isFinite } && values.contains { $0 != 0 })
                }
            }
        }
    }
    print("[M] all user counts and row geometries match singleton bytes")
}
func run(_ candidate:Bool) -> MTLCommandBuffer {
    command { e in
        for v in 0..<MAX_VISITS {
            if candidate { block(e,layers44[v],jobBuffer,groups[v],output,rowsPerLane) }
            else if width==1 { oldSingle(e,v) }
            else { encodeReal(e,v,check.visits[v],width:width) }
        }
    }
}
func median(_ xs:[Double]) -> Double {
    let s=xs.sorted()
    return (s[(s.count-1)/2]+s[s.count/2])*0.5
}
checkCodes()
validateUsers()
let cal=warmOnce(reps:8)
let warm=max(1,min(256,Int(25*8/max(cal,0.01))))
print("[M] warm_ms=\(warmOnce(reps:warm)) width=\(width) rows_per_thread=\(rowsPerLane) jobs=\(jobs.count/TILE_WORDS) old_tiles=\(check.tilesTotal)")
var ab=[Double](), ba=[Double](), olds=[Double](), news=[Double]()
for i in -2..<8 {
    if i>=4 && i%2==0 && totalGPU+4*(olds.max()!+news.max()!)>590 { break }
    autoreleasepool {
        let firstOld=i.isMultiple(of:2)
        let a=run(false), b=run(true)
        let first=submit(firstOld ? a:b)
        let second=submit(firstOld ? b:a)
        let (old,new)=firstOld ? (first,second):(second,first)
        if i>=0 {
            if firstOld { ab.append(old-new) } else { ba.append(old-new) }
            olds.append(old)
            news.append(new)
        }
        print("[M] pair=\(i) order=\(firstOld ? "AB":"BA") old=\(old) new=\(new) saved=\(old-new) total_gpu_ms=\(totalGPU)")
    }
}
precondition(ab.count == ba.count && !ab.isEmpty)
let threshold = width==8 ? 2.8 : width==4 ? 0.95 : -0.03*median(olds)
for t in 0..<width {
    for name in ["h13","rows"] {
        let off=t*arenaBytes+arenaOff[name]!
        for buf in [scratch,output] {
            let row=UnsafeBufferPointer(start:(buf.contents()+off).assumingMemoryBound(to:Float.self),count:H*8)
            precondition(row.allSatisfy { $0.isFinite } && row.contains { $0 != 0 })
        }
    }
}
print("[M] width=\(width) rows_per_thread=\(rowsPerLane) baseline_ms=\(median(olds)) block_ms=\(median(news)) AB_saved=\(median(ab)) BA_saved=\(median(ba)) gpu_ms=\(totalGPU) result=\(min(median(ab),median(ba))>=threshold ? "KEEP":"KILL")")
