extension Engine {
    struct Plan {
        let query: Ref
        let args: Data
        let sources: [Int]
        let queries: Int
    }
    func install(_ url: URL) throws {
        let lib = try device.makeLibrary(URL:url)
        for name in ["early_score","late_attn_res","late_attn_res_norm","wide_copy","wide_mx"] {
            pipes[name] = try device.makeComputePipelineState(function:lib.makeFunction(name:name)!)
            precondition(pipes[name]!.threadExecutionWidth == 32)
        }
        precondition(layout != nil)
        scores = device.makeBuffer(length:96*256, options:.storageModeShared)!
    }
    func early(_ index:Int) {
        guard wideMode == "wide" else { return }
        let p = plans[index]
        bind("early_score",[at("R"),p.query,(scores,index*256)],none,token:0)
        p.args.withUnsafeBytes { enc.setBytes($0.baseAddress!,length:$0.count,index:3) }
        enc.dispatchThreadgroups(MTLSize(width:p.sources.count-1,height:1,depth:1),
                                 threadsPerThreadgroup:MTLSize(width:768,height:1,depth:1))
    }
    func wideResidual<A>(_ kernel:String,_ buffers:[Ref],_ a:A,_ sources:[Int],_ nq:Int) {
        // Cross-pass messages and prompt chunks remain stock.
        if nq == 2 || active.count != 1 {
            return groups(kernel,buffers,a,1,by:768)
        }
        let index = cursor
        cursor += 1
        let bytes = withUnsafeBytes(of:a) { Data($0) }
        if wideMode == "plan" {
            precondition(index == plans.count && (2...5).contains(sources.count))
            plans.append(Plan(query:buffers[1],args:bytes,sources:sources,queries:nq))
        }
        if wideMode == "wide" {
            let p=plans[index]
            precondition(p.sources == sources && p.args == bytes && p.query.1 == buffers[1].1)
            groups("late_"+kernel,buffers+[(scores,index*256)],a,1,by:768)
        } else {
            groups(kernel,buffers,a,1,by:768)
        }
        if let audit {
            then()
            groups("wide_copy",[buffers.last!, (audit,index*3*H*4)],none,nq*H/256,by:256)
            then()
        }
    }
    func trial(_ mode:String, tokenID:Int) -> MTLCommandBuffer {
        cursor = 0
        wideMode = mode
        setToken(tokenID)
        let command=step(pos:0,head:false)
        precondition(cursor == 96)
        return command
    }
    func mxTrial(_ useSIMD:Bool, down:Bool, count:Int) -> MTLCommandBuffer {
        let n=8, cols = down ? 8*1152 : H
        let x=at(down ? "act":"moe_x"), y=at(down ? "actq":"xq")
        active=0..<n
        defer { active=0..<1 }
        cb=queue.makeCommandBuffer()!
        open()
        for _ in 0..<count {
            if useSIMD {
                bind("wide_mx",[x,y],UInt32(arena.size/4),token:0)
                enc.dispatchThreadgroups(MTLSize(width:cols/128,height:n,depth:1),
                                         threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1))
            } else {
                quantise(false,x,y,rows:down ? 8:1,cols:down ? 1152:H)
            }
            then()
        }
        enc.endEncoding()
        return cb
    }
    func poisonMX(_ down:Bool) {
        for t in 0..<8 {
            let start = at(down ? "actq":"xq").1 + t*arena.size
            memset(scratch.contents()+start,0xff,(down ? 8*1152:H)*4)
        }
    }
}
