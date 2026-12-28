// Compiled next to the private helpers in an ephemeral Engine.swift.
extension Engine {
    func install(_ url: URL) throws {
        let lib = try device.makeLibrary(URL: url)
        for name in ["light_grid", "light_nv", "light_mx", "light_copy", "light_mx_simd"] {
            pipes[name] = try device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        precondition(pipes["light_mx_simd"]!.threadExecutionWidth == 32)
        precondition(layout != nil && pipes["attention_ungated"] != nil)
        frozen = device.makeBuffer(length:scratch.length, options:.storageModeShared)!
    }

    func saved(_ name: String, _ start: Int = 0) -> Ref { (frozen, at(name, start).1) }
    var nv: Bool { stopVisit != 44 }
    var layer: Int { VisitPlan.layers[stopVisit] }
    var prefix: String { "layers.\(layer)." }
    var blocks: [Int] { stopVisit == 44 ? [0,1,2,3] : [0,1] }
    var partial: Int { stopVisit == 44 ? 4 : stopVisit == 20 ? 5 : 2 }
    var bank: [Int]? { stopVisit == 20 ? [2,3] : nil }

    // The current-position KV and conv rows are overwritten, never read
    // from a prior repetition. Write the result to an unused residual slot
    // so the next replay starts from the original, immutable partial.
    private func oneVisit() {
        visit(layer, stopVisit, pos:0, blocks:blocks, partial:partial,
              next:stopVisit == 20 ? 4 : 6, bank:bank)
    }

    private func tail(_ nv: Bool) {
        if mode == "merged" {
            groups(nv ? "light_nv" : "light_mx", [at("h13"), at("gamma"), at("act"), at("actq")],
                   none, nv ? 8 : 16, by:nv ? 72 : 18)
            return then()
        }
        acrossTokens("swiglu", [at("h13"), at("gamma"), at("act")], 9216)
        if mode == "narrow" { enc.memoryBarrier(resources:[scratch]) }
        else { then() }
        if mode == "mxWide" {
            precondition(!nv)
            groups("quant_mxfp8", [at("act"),at("actq")], none, 16, by:18)
            then()
        } else if mode == "mxSIMD" {
            precondition(!nv)
            groups("light_mx_simd", [at("act"),at("actq")], none, 72, by:128)
            then()
        } else if mode != "omitQuant" {
            quantise(nv, mode == "oldQuant" ? saved("act") : at("act"), at("actq"), rows:8, cols:1152)
            then()
        }
    }

    private func test(_ kind: String, old: Bool) {
        if kind == "quant" {
            quantise(nv, old ? saved("act") : at("act"), at("actq"), rows:8, cols:1152)
        } else {
            let query = weight("attn_res.mlp_queries.\(layer)")
            mode = old ? "oldRes" : "base"
            if bank != nil { attnRes(blocks+[partial], plus:7, query, 1, at("u")) }
            else { attnResNorm(blocks+[partial], plus:7, query, prefix+"mlp_norm.weight", at("moe_x")) }
            mode = "base"
        }
        then()
    }

    private func producer(_ kind: String, _ seed: MTLBuffer) {
        if kind == "quant" {
            acrossTokens("swiglu", [at("h13"), at("gamma"), at("act")], 9216)
        } else {
            groups("light_copy", [(seed,0),slot(7)], none, H/32, by:32)
        }
        then()
    }

    // A common route on disjoint outputs terminates each fragment. H and
    // L always execute in the same order. T is inserted after either one.
    private func separator(_ sink: MTLBuffer) {
        groups("route", [saved("zeta"), weight(prefix+"mlp.gate.bias"), (sink,0), (sink,32)], none, 1, by:32)
        then()
    }

    private func context(_ kind: String, _ placement: String, _ rep: Int, _ sink: MTLBuffer) {
        // Rotate the projection to avoid fitting one repeatedly used weight in cache.
        gemv("layers.\(rep%24).attn.wq_du.weight", saved("xi"), (sink,256), rows:3072)
        then()
        if placement == "heavy" { test(kind, old:true) }
        separator(sink)
        norm(saved("moe_x"), prefix+"mlp_norm.weight", (sink,16384))
        then()
        if placement == "light" { test(kind, old:true) }
        separator(sink)
    }

    func replay(_ suite: String, _ variant: String, _ reps: Int, _ seed: MTLBuffer, _ sink: MTLBuffer) -> MTLCommandBuffer {
        mode = "base"
        cb = queue.makeCommandBuffer()!
        open()
        for i in 0..<reps {
            switch suite {
            case "visit":
                switch variant {
                case "batchQuant": mode = "omitQuant"
                case "batchRes": mode = "omitRes"
                default: mode = variant
                }
                oneVisit()
            case "tail":
                mode = variant
                tail(nv)
            case "grid", "scale":
                let g = Int(variant)!
                groups("light_grid", [at("h13"), at("gamma"), at("act")], none, g,
                       by:suite == "grid" ? 512/g : 256)
                then()
            case "mxGrid":
                let g = Int(variant)!
                groups("quant_mxfp8", [at("act"), at("actq")], none, g, by:288/g)
                then()
            case "quant", "res":
                switch variant {
                case "alone": test(suite, old:false)
                case "control": separator(sink)
                case "plus":
                    test(suite, old:false)
                    separator(sink)
                case "fresh", "old":
                    producer(suite, seed)
                    test(suite, old:variant == "old")
                case "heavy", "light", "neither":
                    context(suite, variant, i, sink)
                default: fatalError(variant)
                }
            default: fatalError(suite)
            }
        }
        // Same number of real visits and target dispatches. Move the target
        // into one trailing burst while leaving exact preseeded outputs.
        if variant == "batchQuant" || variant == "batchRes" {
            mode = "base"
            for _ in 0..<reps { test(variant == "batchQuant" ? "quant" : "res", old:false) }
        }
        enc.endEncoding()
        return cb
    }
}
