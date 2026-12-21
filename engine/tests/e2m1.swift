// Build with swiftc -O -j 2. Run via probes/harness/ixprobe --lease gpu from the repo root.
import Foundation
import Metal

// Exercise the production rounding helper, including the sign of a rounded zero.
func source(_ file: String) throws -> String {
    try String(contentsOfFile: "engine/kernels/" + file, encoding: .utf8)
}
let kernel = try source("moe.metal").replacingOccurrences(of: "#include \"common.h\"", with: source("common.h"))
let check = """
kernel void check(device const float2 *input [[buffer(0)]], device float *out [[buffer(1)]],
                  device float2 *pair [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = scaled_e2m1(input[i].x, input[i].y);
    if (i < 256) {
        // Fill neighbouring nibbles with ones to expose any masking error.
        uint word = 0xfff0fff0u | (i & 15) | ((i >> 4) << 16);
        pair[i] = e2m1_pair(word);
    }
}
"""
let device = MTLCreateSystemDefaultDevice()!
let options = MTLCompileOptions()
options.mathMode = .safe
let lib = try device.makeLibrary(source: kernel + "\n" + check, options: options)
let pipe = try device.makeComputePipelineState(function: lib.makeFunction(name: "check")!)

// Test each midpoint and its neighbours at every finite nonnegative E4M3 scale.
var cases: [SIMD2<Float>] = [], expected: [Float] = []
let levels: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
for b in 0...126 {
    let e = b >> 3, m = Float(b & 7)
    let s = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
    for sign: Float in [-1, 1] {
        for i in 0..<7 {
            let mid = s * (levels[i] + levels[i + 1]) * 0.5
            for v in [mid.nextDown.nextDown, mid.nextDown, mid, mid.nextUp, mid.nextUp.nextUp] {
                let code = v < mid || (v == mid && i % 2 == 0) ? i : i + 1
                cases.append(SIMD2(sign * v, s))
                expected.append(s == 0 ? 0 : sign * levels[code] * s)
            }
        }
    }
}
let input = device.makeBuffer(bytes: cases, length: cases.count * MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared)!
let output = device.makeBuffer(length: cases.count * MemoryLayout<Float>.stride, options: .storageModeShared)!
let pairs = device.makeBuffer(length: 256 * MemoryLayout<SIMD2<Float>>.stride, options: .storageModeShared)!
let queue = device.makeCommandQueue()!
let cb = queue.makeCommandBuffer()!
let enc = cb.makeComputeCommandEncoder()!
enc.setComputePipelineState(pipe)
enc.setBuffer(input, offset: 0, index: 0)
enc.setBuffer(output, offset: 0, index: 1)
enc.setBuffer(pairs, offset: 0, index: 2)
enc.dispatchThreads(MTLSize(width: cases.count, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
enc.endEncoding()
cb.commit()
cb.waitUntilCompleted()
if let error = cb.error { throw error }
let result = output.contents().assumingMemoryBound(to: Float.self)
for i in cases.indices {
    precondition(result[i].bitPattern == expected[i].bitPattern,
                 "input \(cases[i]) expected \(expected[i]) got \(result[i])")
}
print("\(cases.count) [M] midpoint and neighbour cases matched")
let weights = pairs.contents().assumingMemoryBound(to: SIMD2<Float>.self)
for b in 0..<256 {
    for (lane, n) in [b & 15, b >> 4].enumerated() {
        let value = n & 8 == 0 ? levels[n & 7] : -levels[n & 7]
        precondition(weights[b][lane].bitPattern == value.bitPattern, "pair \(b) lane \(lane)")
    }
}
print("256 [M] signed weight pairs matched")
