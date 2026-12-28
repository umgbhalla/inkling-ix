"""Preserve the upstream vector loads, softmax and FMAs, then normalize each half."""
from pathlib import Path

stream = Path("../../../engine/kernels/stream.metal").read_text()
parts = ['#include "common.h"', next(s for s in stream.splitlines() if s.startswith("struct ResArgs"))]
for message in (False, True):
    if message:
        p = stream[stream.index("kernel void attn_res("):]
        p = p[:p.index("\n}")+2]
        p = p.replace("void attn_res(", "void message_pair(")
        p = p.replace("constant ResArgs &a [[buffer(3)]]",
                      "device float *pair [[buffer(3)]], constant ResArgs &a [[buffer(4)]]")
        p = p.replace("bool many = a.nq == 3, two = a.nq >= 2;",
                      "bool many = false, two = true;\n    threadgroup float2 staged[H];")
        write = "out[H + c[i]] = o1[i] / zS.y;"
        assert p.count(write) == 2
        p = p[:p.rindex(write)] + """staged[c[i]] = float2(o0[i]/zS.x,o1[i]/zS.y);
            out[H + c[i]] = staged[c[i]].y;
        }
    }
"""
        typ = "float2"
        stores = """pair[c] = bf(values[k].x*gain.x);
            pair[2*H+c] = bf(values[k].y*gain.y);"""
    else:
        p = stream[stream.index("kernel void attn_res_norm("):]
        p = p[:p.index("    threadgroup float partN[8];")]
        p = p.replace("void attn_res_norm(", "void attn_res_pair(")
        p = p.replace("device const ushort *w [[buffer(2)]], device float *out [[buffer(3)]]",
                      "device float *out [[buffer(2)]], device float *pair [[buffer(3)]]")
        p = p.replace("uS", "staged")
        p += "    out[c.x]=staged[c.x]; out[c.y]=staged[c.y]; out[c.z]=staged[c.z];\n"
        typ = "float"
        stores = """float d = bf(values[k]*gain);
            pair[c] = d;
            if (a.nq==3) { pair[4*H+c]=d; pair[6*H+c]=d; }"""
    assert "device float *pair" in p
    # Restrict contraction control to the pair_norm sum. Leave the mix unchanged.
    p += """
    threadgroup TYPE partial[8];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    TYPE values[9];
    if (tid < 256) {
        #pragma clang fp contract(off)
        TYPE sum = 0;
        UNROLL for (uint k=0; k<9; ++k) {
            TYPE v = staged[tid+k*256];
            values[k] = v;
            sum += v*v;
        }
        sum = simd_sum(sum);
        if (simd_is_first()) partial[sg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 256) {
        TYPE sum = 0;
        for (uint i=0;i<8;i++) sum += partial[i];
        TYPE gain = 1.0f/sqrt(sum/H+EPS);
        UNROLL for (uint k=0;k<9;k++) {
            uint c=tid+k*256;
            STORES
        }
    }
}
""".replace("TYPE", typ).replace("STORES", stores)
    parts.append(p)
Path("build/fold.metal").write_text("\n".join(parts))
