"""Candidate schedules for probes/megakernel/ix-metal/cut.

Called by build.sh on the disposable cut Engine.swift copy. Each schedule is behind
Cut.on(name) so pair mode compares today against the selected candidate.
"""
import sys

p = sys.argv[1]
s = open(p).read()


def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)


# ---------------------------------------------------------------------------
# gate-wo: fold apply_gate into windowed_wo. The late gate projection stores
# sigmoid(bf(total)); windowed_wo_gated multiplies attn by it on its lanes.
sub(
    'private func gemv(_ matrix: String, _ x: Ref, _ y: Ref, rows: Int, cols: Int = H, round: Bool = true) {',
    'private func gemv(_ matrix: String, _ x: Ref, _ y: Ref, rows: Int, cols: Int = H, round: Bool = true, gateSigmoid: Bool = false) {',
)
sub(
    '                bind("windowed", [data,x,y], (UInt32(cols),UInt32(round ? 1 : 0),UInt32(z.packed)), token: 0)',
    '                bind("windowed", [data,x,y], (UInt32(cols),UInt32(gateSigmoid ? 2 : (round ? 1 : 0)),UInt32(z.packed)), token: 0)',
)
sub(
    '            return groups("gemv", [weight(matrix), x, y], SIMD2<UInt32>(UInt32(cols), round ? 1 : 0), rows / 2, by: 32)',
    '            precondition(!gateSigmoid)\n'
    '            return groups("gemv", [weight(matrix), x, y], SIMD2<UInt32>(UInt32(cols), round ? 1 : 0), rows / 2, by: 32)',
)
sub(
    '    private func attend(_ l: Int, _ v: Int, _ owners: [Owner], gateInput: Ref? = nil) {',
    '    private func attend(_ l: Int, _ v: Int, _ owners: [Owner], gateInput: Ref? = nil, gateSigmoid: Bool = false) {',
)
sub(
    '''        if let gateInput {
            precondition(owners.count == 1 && blocks(owners[0]) == 1 && active.count == 1)
            gemv(a + "gate_attn.weight", gateInput, at("gate"), rows: 3072)
            then()
            groups("apply_gate", [at("attn"), at("gate")], none, 24, by: 32)
            return then()
        }''',
    '''        if let gateInput {
            precondition(owners.count == 1 && blocks(owners[0]) == 1 && active.count == 1)
            gemv(a + "gate_attn.weight", gateInput, at("gate"), rows: 3072, gateSigmoid: gateSigmoid)
            then()
            if gateSigmoid { return }
            groups("apply_gate", [at("attn"), at("gate")], none, 24, by: 32)
            return then()
        }''',
)
sub(
    '''        } else {  // one token: fused kv_store + query + attention, and wo_ud + conv
            attend(l, v, [(lane, pos)], gateInput: overlapGate ? xi[0] : nil)
            if let layout, let z = layout.matrices[a + "wo_ud.weight"] {
                let data = (layout.compact,z.compact)
                bind("windowed_wo",[data,at("attn"),hist(2),weight(L+"attn_sconv.weight"),slot(A)],
                     (UInt32(z.cols),p,UInt32(z.packed)), token:0)
                enc.setBuffer(layout.map,offset:z.map,index:6)
                enc.dispatchThreadgroups(MTLSize(width:H/2,height:1,depth:1),
                    threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
            } else {
                groups("wo_conv", [weight(a + "wo_ud.weight"), at("attn"), hist(2), weight(L + "attn_sconv.weight"),
                                   slot(A)], SIMD2<UInt32>(3072, p), H / 2, by: 32)
            }
            then()
        }''',
    '''        } else {  // one token: fused kv_store + query + attention, and wo_ud + conv
            let gateFold = Cut.on("gate-wo") && overlapGate && onVisit == nil
                && layout?.matrices[a + "wo_ud.weight"] != nil
                && pipes["windowed_wo_gated"] != nil && pipes["windowed"] != nil
            attend(l, v, [(lane, pos)], gateInput: overlapGate ? xi[0] : nil, gateSigmoid: gateFold)
            if let layout, let z = layout.matrices[a + "wo_ud.weight"] {
                let data = (layout.compact,z.compact)
                if gateFold {
                    bind("windowed_wo_gated",
                         [data,at("attn"),at("gate"),hist(2),weight(L+"attn_sconv.weight"),slot(A)],
                         (UInt32(z.cols),p,UInt32(z.packed)), token:0)
                    enc.setBuffer(layout.map,offset:z.map,index:7)
                } else {
                    bind("windowed_wo",[data,at("attn"),hist(2),weight(L+"attn_sconv.weight"),slot(A)],
                         (UInt32(z.cols),p,UInt32(z.packed)), token:0)
                    enc.setBuffer(layout.map,offset:z.map,index:6)
                }
                enc.dispatchThreadgroups(MTLSize(width:H/2,height:1,depth:1),
                    threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
            } else {
                groups("wo_conv", [weight(a + "wo_ud.weight"), at("attn"), hist(2), weight(L + "attn_sconv.weight"),
                                   slot(A)], SIMD2<UInt32>(3072, p), H / 2, by: 32)
            }
            then()
        }''',
)

# ---------------------------------------------------------------------------
# w2-end: one NVFP4 second-projection kernel does w2 + sum of slots + epilogue.
sub(
    '''        quantise(nv, at("act"), at("actq"), rows: 8, cols: 1152)
        then()
        expert(nv, e + "w2_weight", at("actq"), at("rows"), cols: 1152, perSlot: true)
        then()''',
    '''        quantise(nv, at("act"), at("actq"), rows: 8, cols: 1152)
        then()
        let fusedEnd = Cut.on("w2-end") && active.count == 1 && owners == nil && nv
            && (pipes["expert_nvfp4_end"].map { $0.threadExecutionWidth == 32 && $0.maxTotalThreadsPerThreadgroup >= 256 } ?? false)
        if fusedEnd {
            bind("expert_nvfp4_end",
                 [weight(e + "w2_weight"), weight(e + "w2_weight_scale"), weight(e + "w2_weight_amax"),
                  weight(e + "w2_weight_outer_scale_denominator"), at("ids"), at("actq"), (fp8Table, 0),
                  hist(3), weight(L + "mlp_sconv.weight"), slot(partial), slot(A), slot(next),
                  at("moe_out"), at("F")],
                 SIMD4<UInt32>(UInt32(1152), UInt32(1), p, boundary ? UInt32(1) : UInt32(0)), token: 0)
            enc.dispatchThreadgroups(MTLSize(width: H / 4, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            then()
            return
        }
        expert(nv, e + "w2_weight", at("actq"), at("rows"), cols: 1152, perSlot: true)
        then()''',
)

open(p, 'w').write(s)
