import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_fma(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* c [[buffer(2)]], device float* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  out[gid] = a[gid] * b[gid] + c[gid];
  out[gid + 1024] = fma(a[gid], b[gid], c[gid]);
}
kernel void k_unary(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid];
  out[gid] = exp(v);
  out[gid + 1024] = tanh(v);
  out[gid + 2048] = rsqrt(v);
  out[gid + 3072] = log(v);
  out[gid + 4096] = sin(v);
}
"""
let q = dev.makeCommandQueue()!
let N = 1024
func fbits(_ f: Float) -> UInt32 { f.bitPattern }
var a = [Float](repeating: 0, count: N), b = [Float](repeating: 0, count: N), c = [Float](repeating: 0, count: N)
for i in 0..<N { a[i] = 1.0000001 + Float(i)*1e-7; b[i] = 0.9999999 + Float(i)*1e-7; c[i] = -Float(i)*1e-7 }
let xs: [Float] = [0.001, 0.1, 0.5, 1.0, 2.0, 3.14159, 10.0, 100.0, 1000.0]
var x = [Float](repeating: 0, count: N)
for i in 0..<N { x[i] = xs[i % xs.count] * (1.0 + Float(i)*0.0001) }
let ab = dev.makeBuffer(bytes: a, length: N*4, options: .storageModeShared)!
let bb = dev.makeBuffer(bytes: b, length: N*4, options: .storageModeShared)!
let cb = dev.makeBuffer(bytes: c, length: N*4, options: .storageModeShared)!
let xb = dev.makeBuffer(bytes: x, length: N*4, options: .storageModeShared)!
let o2 = dev.makeBuffer(length: N*4*2, options: .storageModeShared)!
let ou = dev.makeBuffer(length: N*4*5, options: .storageModeShared)!
let fns: [(String,(Double)->Double)] = [("exp",exp),("tanh",tanh),("rsqrt",{1.0/sqrt($0)}),("log",log),("sin",sin)]

let configs: [(String, MTLMathFloatingPointFunctions, MTLMathMode, Bool)] = [
  ("fast/safe/def", .fast, .safe, false),
  ("precise/safe/def", .precise, .safe, false),
  ("precise/relaxed/def", .precise, .relaxed, false),
  ("precise/fast/def", .precise, .fast, false),
  ("fast/safe/inv", .fast, .safe, true),
  ("precise/safe/inv", .precise, .safe, true),
  ("fast/fast/inv", .fast, .fast, true),
]
for (name, fp, mm, inv) in configs {
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
  opts.mathFloatingPointFunctions = fp; opts.mathMode = mm; opts.preserveInvariance = inv
  do {
    let lib = try dev.makeLibrary(source: src, options: opts)
    let pF = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k_fma")!)
    let pU = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k_unary")!)
    let cb1 = q.makeCommandBuffer()!
    let e1 = cb1.makeComputeCommandEncoder()!
    e1.setComputePipelineState(pF); e1.setBuffer(ab, offset:0, index:0); e1.setBuffer(bb, offset:0, index:1); e1.setBuffer(cb, offset:0, index:2); e1.setBuffer(o2, offset:0, index:3)
    e1.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e1.endEncoding(); cb1.commit(); cb1.waitUntilCompleted()
    let oo = o2.contents().bindMemory(to: Float.self, capacity: N*2)
    var fmaMatch = 0
    for i in 0..<N {
      let refFma = Float(Double(a[i])*Double(b[i]) + Double(c[i]))
      if fbits(oo[i]) == fbits(refFma) { fmaMatch += 1 }
    }
    let cb2 = q.makeCommandBuffer()!
    let e2 = cb2.makeComputeCommandEncoder()!
    e2.setComputePipelineState(pU); e2.setBuffer(xb, offset:0, index:0); e2.setBuffer(ou, offset:0, index:1)
    e2.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
    let uo = ou.contents().bindMemory(to: Float.self, capacity: N*5)
    var parts: [String] = []
    for (k, fn) in fns.enumerated() {
      var maxUlp = 0, sum = 0, n = 0
      for i in 0..<N {
        let ref = Float(fns[k].1(Double(x[i]))); let got = uo[k*N+i]
        if ref.isFinite && got.isFinite && ref != 0 {
          let ulp = abs(Int64(fbits(got)) - Int64(fbits(ref)))
          if ulp > Int64(maxUlp) { maxUlp = Int(ulp) }
          sum += Int(min(ulp, 100000)); n += 1
        }
      }
      parts.append(String(format: "%@=%d/%.2f", fn.0, maxUlp, Double(sum)/Double(max(n,1))))
    }
    print("CFG \(name) fmaMatch=\(fmaMatch)/\(N) \(parts.joined(separator: " "))")
  } catch { print("CFG \(name) FAIL \(error)") }
}
