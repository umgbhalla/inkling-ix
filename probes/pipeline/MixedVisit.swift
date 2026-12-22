// The build script appends the probe extensions to a private copy of Engine.swift.
// No kernels, constants, arithmetic or dispatches in the shipped executable change.

/// A run of consecutive inputs sharing one visit's causal KV and convolution history.
/// Runs at later recurrences come first. P1, when used, occupies the final rows.
struct Run {
    let row: Int
    let pos: Int
    let count: Int
    let lane: Int
    let depth: Int
    let adapted: Bool

    var end: Int { row + count }
    func visit(_ layer: Int) -> Int {
        if layer < 6 { return layer }
        if layer >= 18 { return layer + 24 }
        return layer + (depth - 1) * 12
    }
}

extension Engine {
    // P1 has different attention weights. Use separate projections only where the
    // matrices differ. The expert batches always contain both kinds of rows.
    private func projection(_ name: String, _ x: Ref, _ y: Ref, _ rows: Int,
                            _ cols: Int, _ cut: Int, _ overlay: Weights?) {
        let all = active
        if cut > 8 && cut < all.count {
            // The prompt kernel stores all 16 padded rows [S]. At a weight
            // boundary that could race the adapter, so use masked step tiles.
            for start in stride(from: 0, to: cut, by: 8) {
                let args = SIMD4(UInt32(cols), 1, UInt32(arena.size/4), UInt32(min(8, cut-start)))
                group("gemm_step", [weight(name),x,y], args, rows/16, by:512, token:start)
            }
        } else if cut > 0 {
            active = 0..<cut
            gemv(name, x, y, rows: rows, cols: cols)
            active = all
        }
        if cut == all.count { return }
        let weights = overlay!
        precondition(weights.shape(name) == [rows, cols])
        let refs = [(weights.buffer, weights[name]), x, y]
        let n = all.count - cut
        let args = SIMD4(UInt32(cols), 1, UInt32(arena.size / 4), UInt32(n))
        if n == 1 {
            group("gemv", refs, SIMD2(UInt32(cols), 1), rows / 2, by: 32, token: cut)
        } else if n <= 8 {
            group("gemm_step", refs, args, rows / 16, by: 512, token: cut)
        } else {
            // Used only by the draft prefill. All adapter rows are multiples of 32.
            precondition(cut == 0 && rows % 32 == 0)
            bind("gemm_prompt32", refs, args, token: 0)
            enc.dispatchThreadgroups(MTLSize(width: rows / 32, height: (n+15)/16, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        }
    }

    // (L1-L5) Use canonical slots 2 and 3 for this pass, 5 and 6 for its predecessor.
    // The first pass has no predecessor. Its local K/V use the ordinary attention input.
    private func waveInputs(_ l: Int, _ sources: [Int], _ controlled: Int, _ cut: Int, _ overlay: Weights?) {
        let L = "layers.\(l).", a = L + "attn.", global = GLOBAL.contains(l)
        let all = active
        let xi = (0..<3).map { at("xi", $0 * H) }
        let raw = (0..<3).map { sources.count == 1 ? slot(sources[0]) : at("s", global ? $0 * H : 0) }
        if sources.count > 1 {
            attnRes(sources, weight("attn_res.attn_queries.\(l - 1)"), global ? 3 : 1, at("s"))
        }
        func normalize(_ values: [Ref]) {
            for (j, key) in ["q", "k", "v"].enumerated() {
                if j == 0 || global || controlled > 0 {
                    norm(values[j], L + (global ? "\(key)_input_norm.weight" : "attn_norm.weight"), xi[j])
                }
            }
        }
        if controlled > 0 {
            active = 0..<controlled
            let row = 2 * (l - 6) * H * 4
            attnRes([5,6], weight("middle_cycle_cross_pass_queries", row), 2, at("msg"))
            attnRes([5,6], weight("middle_cycle_cross_pass_kv_queries", row), 2, at("msg", 2*H))
            then()
            let streams = control(L, [("attn",0),("k",2),("v",3)], raw)
            then()
            normalize(streams)
        } else {
            then()
        }
        if controlled < all.count {
            active = controlled..<all.count
            normalize(raw)
        }
        then()
        active = all
        let k = global || controlled > 0 ? xi[1] : xi[0]
        let v = global || controlled > 0 ? xi[2] : xi[0]
        projection(a + "wq_du.weight",xi[0],at("qraw"),3072,H,cut,overlay)
        projection(a + "wk_dv.weight",k,at("kraw"),1024,H,cut,overlay)
        projection(a + "wv_dv.weight",v,at("vraw"),1024,H,cut,overlay)
        projection(a + "wr_du.weight",xi[0],at("rel"),384,H,cut,overlay)
        gemv(a + "gate_attn.weight", xi[0], at("gate"), rows: 3072)
        gemv(a + "attn_sink_proj.weight", xi[0], at("sink"), rows: 24)
        if global {
            gemv(a + "k_sconv.weight_proj", k, at("ktap"), rows: 32)
            gemv(a + "v_sconv.weight_proj", v, at("vtap"), rows: 32)
        }
        then()
    }

    // (L7-L19) Run independent KV/attention groups, then a single shared output product.
    private func waveAttention(_ l: Int, _ runs: [Run], _ cut: Int, _ overlay: Weights?) {
        let L = "layers.\(l).", a = L + "attn.", global = GLOBAL.contains(l)
        let tap = global ? "static_w" : "weight", span = UInt32(arena.size / 4)
        let window = UInt32(global ? 0 : KVLayout.window)
        let q = [at("qraw"), at("rel"), weight(a + "q_l2_clip.scale"), weight(a + "rel_l2_clip.scale"),
                 weight(a + "rel_logits_proj.proj"), at("q"), at("bias")]
        func start(_ r: Run) -> Int { kv.starts[r.visit(l)] + r.lane * kv.bytes }
        func ring(_ r: Run, _ i: Int) -> Ref { history(r.visit(l), i, r.lane) }
        func save(_ name: String, _ r: Run, _ stream: Int, _ width: Int) {
            let keep = r.count <= KVLayout.draft ? r.count : 4
            threads("save_history", [at(name),ring(r,stream)],
                    SIMD4(UInt32(r.pos),span,UInt32(r.count),UInt32(width)),keep*width,token:r.row)
        }
        for r in runs {
            let row = start(r)
            let inputs = [at("kraw"),at("vraw"),ring(r,0),ring(r,1),weight(a+"k_sconv."+tap),
                          weight(a+"v_sconv."+tap),at("ktap"),at("vtap"),(keys,row),(values,row)]
            func tau(_ p: Int) -> Float { global ? 1 + 0.1 * log(max(Float(p+1)/8192,1)) : 0 }
            if r.count == 1 && (!global || r.pos < KVLayout.block) {
                let first = global ? 0 : max(0,r.pos+1-KVLayout.window)
                let extra = [at("sink"),at("gate"),at("attn"),at("q"),at("score")]
                group("attention_all", inputs + Array(q.prefix(5)) + extra,
                      (UInt32(r.pos),UInt32(first),UInt32(cap),UInt32(global ? 1 : 0),tau(r.pos)),24,by:256,token:r.row)
            } else {
                group("kv_store",inputs,(UInt32(r.pos),UInt32(global ? 1 : 0),span),8*r.count,by:128,token:r.row)
                bind("query_chunk",q,SIMD2(UInt32(r.pos),span),token:r.row)
                (r.pos..<(r.pos+r.count)).map(tau).withUnsafeBytes {
                    enc.setBytes($0.baseAddress!,length:$0.count,index:8)
                }
                enc.dispatchThreadgroups(MTLSize(width:24*r.count,height:1,depth:1),
                                         threadsPerThreadgroup:MTLSize(width:128,height:1,depth:1))
            }
        }
        then()
        var chunks = false
        for r in runs where r.count > 1 || (global && r.pos >= KVLayout.block) {
            chunks = true
            save("kraw",r,0,1024)
            save("vraw",r,1,1024)
            let row = start(r), grid = attentionGrid(r.count)
            group(grid.kernel,[at("q"),(keys,row),(values,row),at("bias"),at("sink"),at("gate"),at("score"),at("attn")],
                  SIMD4(UInt32(r.pos),span,UInt32(cap),window),grid.groups,by:256,token:r.row)
        }
        if chunks { then() }
        projection(a+"wo_ud.weight",at("attn"),at("wo"),H,3072,cut,overlay)
        then()
        for r in runs {
            threads("conv_static",[at("wo"),ring(r,2),weight(L+"attn_sconv.weight"),slot(7)],
                    (UInt32(r.pos),span,UInt32(r.count)),r.count*H,token:r.row)
        }
        then()
        for r in runs { save("wo",r,2,H) }
    }

    // (L20-L22) Cross-pass MLP messages are defined only for deep rows.
    private func waveMLP(_ l: Int, _ sources: [Int], _ controlled: Int) {
        let L = "layers.\(l).", query = weight("attn_res.mlp_queries.\(l)")
        let all = active, boundary = l % 6 == 0
        let src = boundary ? sources + [7] : sources
        if controlled > 0 {
            active = 0..<controlled
            attnRes(src,plus:boundary ? nil : 7,query,1,at("u"))
            then()
            let value = control(L,[("mlp",1)],[at("u")])[0]
            then()
            norm(value,L+"mlp_norm.weight",at("moe_x"))
        }
        if controlled < all.count {
            active = controlled..<all.count
            attnResNorm(src,plus:boundary ? nil : 7,query,L+"mlp_norm.weight",at("moe_x"))
        }
        active = all
        then()
    }

    // (L23-L28) One planner over all passes, even when some rows used P1 for attention.
    private func waveExperts(_ l: Int, _ runs: [Run], _ partial: Int, _ next: Int) {
        let L = "layers.\(l).", e = L+"mlp.experts.", nv = l < 20
        let span = UInt32(arena.size/4), boundary = UInt32(l % 6 == 0 ? 1 : 0)
        gemv(L+"mlp.gate.weight",at("moe_x"),at("zeta"),rows:128,round:false)
        quantise(nv,at("moe_x"),at("xq"),rows:1,cols:H)
        then()
        acrossTokens("route",[at("zeta"),weight(L+"mlp.gate.bias"),at("ids"),at("gamma")],1,by:32)
        then()
        if active.count > 1 {
            var refs = [at("ids"),at("tiles"),at("grid")]
            if usePairedRows { refs.append((pairGrid,0)) }
            group(usePairedRows ? "plan_rowpair" : "plan_experts",refs,
                  SIMD2(UInt32(active.count),span),1,by:128,token:0)
            then()
        }
        expert(nv,e+"w13_weight",at("xq"),at("h13"),cols:H,perSlot:false)
        then()
        acrossTokens("swiglu",[at("h13"),at("gamma"),at("act")],8*1152)
        then()
        quantise(nv,at("act"),at("actq"),rows:8,cols:1152)
        then()
        expert(nv,e+"w2_weight",at("actq"),at("rows"),cols:1152,perSlot:true)
        then()
        if runs.allSatisfy({ $0.count == 1 }) {
            for r in runs {
                let hist = history(r.visit(l),3,r.lane)
                threads("epilogue",[at("rows"),hist,weight(L+"mlp_sconv.weight"),slot(partial),slot(7),
                                    slot(next),at("moe_out"),at("F")],
                        SIMD2(UInt32(r.pos),boundary),H,token:r.row)
            }
            return then()
        }
        acrossTokens("sum_experts",[at("rows"),at("moe_out")],H)
        then()
        for r in runs {
            threads("residual",[at("moe_out"),history(r.visit(l),3,r.lane),weight(L+"mlp_sconv.weight"),
                                slot(partial),slot(7),slot(next)],
                    SIMD4(UInt32(r.pos),span,UInt32(r.count),boundary),r.count*H,token:r.row)
        }
        then()
        for r in runs {
            let keep = r.count <= KVLayout.draft ? r.count : 4
            threads("save_history",[at("moe_out"),history(r.visit(l),3,r.lane)],
                    SIMD4(UInt32(r.pos),span,UInt32(r.count),UInt32(H)),keep*H,token:r.row)
        }
    }

    // Reuse the original visit for an ordinary single segment. A mixed segment set
    // still calls each physical layer once, sharing the expensive matrix products.
    func waveLayers(_ layers: Range<Int>, _ runs: [Run], _ overlay: Weights? = nil,
                    bank: [Int] = [5,6], pair: [Int] = [2,3]) {
        guard let last = runs.last else { return }
        let core = layers.lowerBound == 6
        let controlled = core ? (runs.first { $0.depth == 1 }?.row ?? last.end) : 0
        let cut = runs.first { $0.adapted }?.row ?? last.end
        var blocks = layers.lowerBound == 0 ? [] : core ? [0] : [0,1,pair[0]]
        var partial = blocks.isEmpty ? 0 : core ? 1 : pair[1]
        active = 0..<last.end
        for l in layers {
            let boundary = l % 6 == 0
            let next = boundary ? (l == 0 ? 1 : core ? pair[l/12] : 4) : partial
            if runs.count == 1 && !last.adapted {
                lane = last.lane
                visit(l,last.visit(l),pos:last.pos,blocks:blocks,partial:partial,next:next,bank:controlled > 0 ? bank : nil)
            } else {
                let sources = blocks + [partial]
                waveInputs(l,sources,controlled,cut,overlay)
                waveAttention(l,runs,cut,overlay)
                waveMLP(l,sources,controlled)
                waveExperts(l,runs,partial,next)
            }
            if boundary { blocks.append(partial) }
            partial = next
        }
        lane = 0
    }
}
