// Facts about Apple's 8x8 matrix instruction that the engine wants to rely on, and what its order costs in decode.
// Run: probes/harness/ixprobe NAME --lease gpu -- ./order PATH/ix.metallib
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let rows = 3072, cols = 2304, tokens = 16, copies = 24
let source = """
#include <metal_stdlib>
using namespace metal;
#define UNROLL _Pragma("clang loop unroll(full)")
kernel void layout(device const float *in [[buffer(0)]], device float2 *out [[buffer(1)]], uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 m, t;
    simdgroup_load(m, in, 8);
    simdgroup_load(t, in, 8, ulong2(0), true);
    out[lane] = reinterpret_cast<thread float2 &>(m);
    out[32 + lane] = reinterpret_cast<thread float2 &>(t);
}
template <typename A, typename B>
kernel void mm(device const B *W [[buffer(0)]], device const A *x [[buffer(1)]], device float *y [[buffer(2)]],
               uint2 g [[threadgroup_position_in_grid]]) {
    simdgroup_float8x8 acc[2][2] = {{simdgroup_float8x8(0), simdgroup_float8x8(0)}, {simdgroup_float8x8(0), simdgroup_float8x8(0)}};
    device const B *w = W + g.x * 16 * 2304;
    for (uint c = 0; c < 2304; c += 8) {
        simdgroup_matrix<A, 8, 8> u[2];
        simdgroup_matrix<B, 8, 8> v[2];
        UNROLL for (uint k = 0; k < 2; k++) simdgroup_load(u[k], x + k * 8 * 2304 + c, 2304);
        UNROLL for (uint i = 0; i < 2; i++) simdgroup_load(v[i], w + i * 8 * 2304 + c, 2304, ulong2(0), true);
        UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < 2; i++)
            simdgroup_multiply_accumulate(acc[k][i], u[k], v[i], acc[k][i]);
    }
    UNROLL for (uint k = 0; k < 2; k++) UNROLL for (uint i = 0; i < 2; i++)
        simdgroup_store(acc[k][i], y + k * 8 * 3072 + g.x * 16 + i * 8, 3072);
}
template [[host_name("ff")]] kernel void mm<float, float>(device const float *, device const float *, device float *, uint2);
template [[host_name("fb")]] kernel void mm<float, bfloat>(device const bfloat *, device const float *, device float *, uint2);
template [[host_name("bb")]] kernel void mm<bfloat, bfloat>(device const bfloat *, device const bfloat *, device float *, uint2);

// One token, chain order. Matrix form: the 8 token rows all hold the same x.
kernel void one_mma(device const bfloat *W [[buffer(0)]], device const float *x [[buffer(1)]], device float *y [[buffer(2)]],
                    uint g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    simdgroup_float8x8 acc[4] = {simdgroup_float8x8(0), simdgroup_float8x8(0), simdgroup_float8x8(0), simdgroup_float8x8(0)};
    device const bfloat *w = W + ulong(g) * 32 * 2304;
    for (uint c = 0; c < 2304; c += 8) {
        simdgroup_float8x8 u;
        simdgroup_load(u, x + c, 0);
        UNROLL for (uint i = 0; i < 4; i++) {
            simdgroup_bfloat8x8 v;
            simdgroup_load(v, w + i * 8 * 2304 + c, 2304, ulong2(0), true);
            simdgroup_multiply_accumulate(acc[i], u, v, acc[i]);
        }
    }
    UNROLL for (uint i = 0; i < 4; i++) simdgroup_store(acc[i], y + g * 32 + i * 8, 3072);
}
// One row per lane.
kernel void one_chain(device const ushort4 *W [[buffer(0)]], device const float4 *x [[buffer(1)]], device float *y [[buffer(2)]],
                      uint row [[thread_position_in_grid]]) {
    device const ushort4 *w = W + ulong(row) * 576;
    float s = 0;
    for (uint c = 0; c < 576; c++) {
        float4 v = as_type<float4>(uint4(w[c]) << 16), u = x[c];
        s = fma(u.x, v.x, s); s = fma(u.y, v.y, s); s = fma(u.z, v.z, s); s = fma(u.w, v.w, s);
    }
    y[row] = s;
}
"""
let options = MTLCompileOptions()
options.mathMode = .safe
let lib = try! device.makeLibrary(source: source, options: options)
let engine = try! device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
// The current engine gives a group two rows. The older engine gave it one.
let paired = engine.functionNames.contains("gemm_32")
guard engine.functionNames.contains("gemv"), paired || engine.functionNames.contains("gemm") else {
    print("Unknown dense kernel layout. Use the matching engine library.")
    exit(2)
}
func make(_ n: Int) -> MTLBuffer { device.makeBuffer(length: n, options: .storageModeShared)! }
let n = rows * cols
let Wf = make(n * 4), W = make(n * copies * 2), xf = make(tokens * cols * 4), xb = make(tokens * cols * 2), y = make(tokens * rows * copies * 4)
var seed: UInt64 = 7
func bits() -> UInt32 { seed = seed &* 6364136223846793005 &+ 1442695040888963407; return UInt32(truncatingIfNeeded: seed >> 32) }
func p<T>(_ b: MTLBuffer, _ t: T.Type) -> UnsafeMutablePointer<T> { b.contents().assumingMemoryBound(to: t) }
/// Random sign, exponent -3...0. Full: all 23 fraction bits, so products must round.
func fill(full: Bool) {
    func r() -> UInt32 { let b = bits(); return (b & 0x80000000) | ((124 + (b >> 23) % 4) << 23) | (b & (full ? 0x7fffff : 0x7f0000)) }
    for i in 0..<n { let v = r(); p(Wf, UInt32.self)[i] = v; p(W, UInt16.self)[i] = UInt16(v >> 16) }
    for i in 0..<tokens * cols { let v = r(); p(xf, UInt32.self)[i] = v; p(xb, UInt16.self)[i] = UInt16(v >> 16) }
}
func run(_ name: String, _ a: MTLBuffer, _ x: MTLBuffer, grid: MTLSize, group: MTLSize, copies: Int, gemv: Bool = false, reps: Int = 6) -> Double {
    let pipe = try! device.makeComputePipelineState(function: (gemv ? engine : lib).makeFunction(name: name)!)
    var best = Double.infinity
    for _ in 0..<reps {
        let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder(dispatchType: .concurrent)!
        enc.setComputePipelineState(pipe)
        for c in 0..<copies {
            enc.setBuffer(a, offset: c * n * 2, index: 0); enc.setBuffer(x, offset: 0, index: 1)
            // one_mma stores eight rows of tokens. Keep concurrent copies disjoint.
            enc.setBuffer(y, offset: c * tokens * rows * 4, index: 2)
            var args = SIMD2<UInt32>(UInt32(cols), 0)
            enc.setBytes(&args, length: 8, index: 3)
            enc.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.error == nil)
        best = min(best, cb.gpuEndTime - cb.gpuStartTime)
    }
    return best / Double(copies)
}
var failed = false
func compare(_ label: String, fused: Bool, bfWeights: Bool = false) {
    var same = 0, total = 0
    let a = p(xf, Float.self), b = p(Wf, Float.self), g = p(y, Float.self)
    for t in 0..<tokens { for r in stride(from: 0, to: rows, by: 29) {
        var s: Float = 0
        for c in 0..<cols {
            let i = r * cols + c, u = a[t * cols + c]
            let v = bfWeights ? Float(bitPattern: UInt32(p(W, UInt16.self)[i]) << 16) : b[i]
            if fused { s.addProduct(u, v) } else { s += u * v }
        }
        total += 1
        if s.bitPattern == g[t * rows + r].bitPattern { same += 1 }
    } }
    if fused && same != total { failed = true }
    print("\(label): \(same) of \(total) bit-equal [M]")
}

let one = MTLSize(width: 1, height: 1, depth: 1), lanes = MTLSize(width: 32, height: 1, depth: 1), tiles = MTLSize(width: rows / 16, height: 1, depth: 1)
for i in 0..<64 { p(xf, Float.self)[i] = Float(i) }
_ = run("layout", xf, y, grid: one, group: lanes, copies: 1, reps: 1)
// layout uses buffer 0 = in, buffer 1 = out
let l = p(y, Float.self)
for (k, name) in ["plain", "transposed"].enumerated() {
    for lane in 0..<32 {
        let r = lane % 8 / 2 + lane / 16 * 4, c = lane % 2 * 2 + lane / 8 % 2 * 4
        for j in 0..<2 {
            let expected = k == 0 ? r * 8 + c + j : (c + j) * 8 + r
            if l[k * 64 + lane * 2 + j] != Float(expected) { failed = true }
        }
    }
    print("layout \(name):", (0..<32).map { "\(Int(l[k * 64 + $0 * 2])),\(Int(l[k * 64 + $0 * 2 + 1]))" }.joined(separator: " "))
}
fill(full: true)
_ = run("ff", Wf, xf, grid: tiles, group: lanes, copies: 1, reps: 1)
compare("products that round, fused chain", fused: true)
compare("products that round, multiply then add", fused: false)
_ = run("fb", W, xf, grid: tiles, group: lanes, copies: 1, reps: 1)
compare("full f32 inputs, bf16 weights, fused chain", fused: true, bfWeights: true)
compare("full f32 inputs, bf16 weights, multiply then add", fused: false, bfWeights: true)
fill(full: false)
for (name, a, x) in [("ff", Wf, xf), ("fb", W, xf), ("bb", W, xb)] {
    let s = run(name, a, x, grid: tiles, group: lanes, copies: 1)
    print(String(format: "%@ 16 tokens %.4f ms %.2f TFLOPS", name, s * 1e3, 2 * Double(n * tokens) / s / 1e12))
    compare("  chain", fused: true)
}
for c in 1..<copies { memcpy(W.contents() + c * n * 2, W.contents(), n * 2) }
for _ in 0..<2 {
    for (name, grid, group, gemv) in [("gemv", MTLSize(width: paired ? rows / 2 : rows, height: 1, depth: 1), lanes, true),
                                      ("one_chain", tiles, MTLSize(width: 16 * 1, height: 1, depth: 1), false),
                                      ("one_chain", MTLSize(width: rows / 32, height: 1, depth: 1), lanes, false),
                                      ("one_mma", MTLSize(width: rows / 32, height: 1, depth: 1), lanes, false)] {
        let s = run(name, W, xf, grid: grid, group: group, copies: copies, gemv: gemv)
        print(String(format: "one token, %d matrices, %@ (%d per group): %.1f us each, %.0f GB/s", copies, name, group.width, s * 1e6, Double(n * 2) / s / 1e9))
    }
}
if failed { print("Unexpected matrix order or lane layout"); exit(1) }
