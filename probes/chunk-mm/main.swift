// How fast can a chunk of 128 tokens go through one dense bf16 matrix, and which forms keep the engine's bits?
// Run: probes/harness/ixprobe NAME --lease gpu -- ./chunk-mm
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let rows = 3072, cols = 2304, tokens = 128

func tile(_ name: String, _ r: Int, _ t: Int, half: Bool) -> String { """
kernel void \(name)(device const ushort2 *W [[buffer(0)]], device const float *xf [[buffer(1)]],
                   device const ushort *xh [[buffer(2)]], device float *y [[buffer(3)]],
                   uint2 g [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint R = \(r), T = \(t), nb = \(cols / 64);
    device const ushort2 *w = W + g.x * R * nb * 32 + lane;
    float2 acc[\(r)][\(t)];
    UNROLL for (uint i = 0; i < R; i++) UNROLL for (uint k = 0; k < T; k++) acc[i][k] = 0;
    for (uint b = 0; b < nb; b++) {
        float2 u[\(t)];
        UNROLL for (uint k = 0; k < T; k++)
            u[k] = \(half ? "as_type<float2>(uint2(((device const ushort2 *)(xh + (g.y * T + k) * \(cols)))[b * 32 + lane]) << 16)"
                          : "((device const float2 *)(xf + (g.y * T + k) * \(cols)))[b * 32 + lane]");
        UNROLL for (uint i = 0; i < R; i++) {
            float2 v = as_type<float2>(uint2(w[(i * nb + b) * 32]) << 16);
            UNROLL for (uint k = 0; k < T; k++) acc[i][k] += v * u[k];
        }
    }
    // finish in rounds of 32 outputs
    threadgroup float2 part[32][32];
    for (uint o = 0; o < R * T; o += 32) {
        UNROLL for (uint i = 0; i < R; i++) UNROLL for (uint k = 0; k < T; k++)
            if (i * T + k >= o && i * T + k < o + 32) part[i * T + k - o][lane] = acc[i][k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (o + lane < R * T) {
            float s = 0;
            for (uint i = 0; i < 32; i++) { s += part[lane][i].x; s += part[lane][i].y; }
            y[(g.y * T + (o + lane) % T) * \(rows) + g.x * R + (o + lane) / T] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
""" }
// Apple's 8x8 matrix instruction. The order of its additions is not documented, so this only shows the ceiling.
func mma(_ name: String, _ r: Int, _ t: Int) -> String { """
kernel void \(name)(device const float *W [[buffer(4)]], device const float *xf [[buffer(1)]], device float *y [[buffer(3)]],
                   uint2 g [[threadgroup_position_in_grid]]) {
    const uint R = \(r), T = \(t);
    simdgroup_float8x8 acc[\(t / 8)][\(r / 8)];
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++) acc[k][i] = simdgroup_float8x8(0);
    device const float *w = W + g.x * R * \(cols), *x = xf + g.y * T * \(cols);
    for (uint c = 0; c < \(cols); c += 8) {
        simdgroup_float8x8 u[\(t / 8)], v[\(r / 8)];
        UNROLL for (uint k = 0; k < T / 8; k++) simdgroup_load(u[k], x + k * 8 * \(cols) + c, \(cols));
        UNROLL for (uint i = 0; i < R / 8; i++) simdgroup_load(v[i], w + i * 8 * \(cols) + c, \(cols), ulong2(0), true);
        UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
            simdgroup_multiply_accumulate(acc[k][i], u[k], v[i], acc[k][i]);
    }
    UNROLL for (uint k = 0; k < T / 8; k++) UNROLL for (uint i = 0; i < R / 8; i++)
        simdgroup_store(acc[k][i], y + (g.y * T + k * 8) * \(rows) + g.x * R + i * 8, \(rows));
}
""" }

let shapes = [("f4x4", 4, 4, false), ("h4x4", 4, 4, true), ("h4x8", 4, 8, true), ("h8x4", 8, 4, true), ("f8x4", 8, 4, false), ("h8x8", 8, 8, true)]
let mmas = [("mma8x8", 8, 8), ("mma16x16", 16, 16), ("mma32x16", 32, 16)]
let source = "#include <metal_stdlib>\nusing namespace metal;\n#define UNROLL _Pragma(\"clang loop unroll(full)\")\n"
    + shapes.map { tile($0.0, $0.1, $0.2, half: $0.3) }.joined(separator: "\n") + "\n"
    + mmas.map { mma($0.0, $0.1, $0.2) }.joined(separator: "\n")
let options = MTLCompileOptions()
options.mathMode = .safe
let lib = try! device.makeLibrary(source: source, options: options)

func make(_ n: Int) -> MTLBuffer { device.makeBuffer(length: n, options: .storageModeShared)! }
let W = make(rows * cols * 2), Wf = make(rows * cols * 4), xf = make(tokens * cols * 4), xh = make(tokens * cols * 2), y = make(tokens * rows * 4)
var seed: UInt64 = 1
func bf() -> UInt16 {  // random bf16 near +-[2^-3, 2)
    seed = seed &* 6364136223846793005 &+ 1442695040888963407
    let r = UInt16(truncatingIfNeeded: seed >> 40)
    return (r & 0x8000) | ((124 + (r >> 7) % 4) << 7) | (r & 127)
}
func fill(_ f: MTLBuffer, _ h: MTLBuffer, _ n: Int) {
    let a = f.contents().bindMemory(to: UInt32.self, capacity: n), b = h.contents().bindMemory(to: UInt16.self, capacity: n)
    for i in 0..<n { let v = bf(); b[i] = v; a[i] = UInt32(v) << 16 }
}
fill(Wf, W, rows * cols)
fill(xf, xh, tokens * cols)

func run(_ name: String, _ r: Int, _ t: Int, reps: Int) -> (Double, Data) {
    let pipe = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
    var best = Double.infinity
    for _ in 0..<reps {
        let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipe)
        for (i, b) in [W, xf, xh, y, Wf].enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        for _ in 0..<4 {
            enc.dispatchThreadgroups(MTLSize(width: rows / r, height: tokens / t, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        precondition(cb.error == nil)
        best = min(best, (cb.gpuEndTime - cb.gpuStartTime) / 4)
    }
    return (best, Data(bytes: y.contents(), count: y.length))
}
let all = shapes.map { ($0.0, $0.1, $0.2) } + mmas
let want = run("f4x4", 4, 4, reps: 3).1
for round in 0..<2 {
    for (name, r, t) in round == 0 ? all : all.reversed() {
        let (s, out) = run(name, r, t, reps: 8)
        print(String(format: "%@  %7.3f ms  %5.2f TFLOPS  bits %@", name.padding(toLength: 9, withPad: " ", startingAt: 0),
                     s * 1e3, 2 * Double(rows * cols * tokens) / s / 1e12, out == want ? "same" : "differ"))
    }
}

// Which order does the matrix instruction add in? Replay candidates on the CPU and compare every bit.
func replay(_ order: (UnsafePointer<Float>, UnsafePointer<Float>) -> Float, _ got: Data, _ label: String) {
    let a = xf.contents().bindMemory(to: Float.self, capacity: tokens * cols), b = Wf.contents().bindMemory(to: Float.self, capacity: rows * cols)
    var same = 0, total = 0
    got.withUnsafeBytes { raw in
        let g = raw.bindMemory(to: Float.self)
        for t in stride(from: 0, to: tokens, by: 5) { for r in stride(from: 0, to: rows, by: 37) {
            total += 1
            if order(a + t * cols, b + r * cols).bitPattern == g[t * rows + r].bitPattern { same += 1 }
        } }
    }
    print("\(label): \(same) of \(total) outputs bit-equal")
}
for (name, r, t) in mmas {
    let got = run(name, r, t, reps: 1).1
    replay({ x, w in var s: Float = 0; for c in 0..<cols { s.addProduct(x[c], w[c]) }; return s }, got, "\(name) fused chain")
    replay({ x, w in var s: Float = 0; for c in 0..<cols { s += x[c] * w[c] }; return s }, got, "\(name) multiply then add")
    replay({ x, w in
        var s: Float = 0
        for c in stride(from: 0, to: cols, by: 8) { var d: Float = 0; for i in 0..<8 { d.addProduct(x[c + i], w[c + i]) }; s += d }
        return s
    }, got, "\(name) sum per 8, then add")
}
