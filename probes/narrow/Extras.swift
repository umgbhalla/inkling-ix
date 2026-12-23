// Appended to Engine.swift only in scratch. Make program swaps outside all timings.
extension Engine {
    func adopt(_ overrides: [String: MTLComputePipelineState]) {
        for (key, pipe) in overrides {
            precondition((pipes[key] != nil || key.hasPrefix("expert_")) && pipe.threadExecutionWidth == 32)
            pipes[key] = pipe
        }
    }

    func routes(_ n: Int) -> [UInt32] {
        (0..<n).flatMap { t in
            let address = scratch.contents() + at("ids").1 + t * arena.size
            return Array(UnsafeBufferPointer(start: address.assumingMemoryBound(to: UInt32.self), count: 8))
        }
    }

    // A separate diagnostic pass stops at each layer to compare the complete
    // expert projections, including selected IDs and gates, before any reuse.
    func expertState(_ n: Int) -> String {
        var hash = SHA256()
        for t in 0..<n {
            for (name, count) in [("ids",8), ("gamma",8), ("h13",8*H), ("rows",8*H)] {
                let start = scratch.contents() + at(name).1 + t * arena.size
                hash.update(bufferPointer: UnsafeRawBufferPointer(start:start,count:count*4))
            }
        }
        return hash.finalize().map { String(format:"%02x",$0) }.joined()
    }

    // Hash verifier state after the clock. Exclude the transient planner's buffers,
    // whose tile order and count are precisely what a planner experiment changes.
    func state(_ n: Int, _ pos: Int) -> String {
        var h = SHA256()
        func add(_ b: MTLBuffer, _ at: Int, _ size: Int) {
            precondition(at >= 0 && at + size <= b.length)
            h.update(bufferPointer: UnsafeRawBufferPointer(start:b.contents()+at,count:size))
        }
        for b in [keys,values,history,token,generated] { add(b,0,b.length) }
        for t in 0..<n {
            for (name, count) in [("R",8*H), ("y",H), ("ids",8), ("rows",8*H), ("gamma",8)] {
                add(scratch,at(name).1+t*arena.size,count*4)
            }
            if n >= 4 { add(scratch,at("logits").1+t*arena.size,VOCAB*4) }
        }
        if let drafter { h.update(data: drafter.snapshot(pos,n)) }
        return h.finalize().map { String(format:"%02x",$0) }.joined()
    }
}
