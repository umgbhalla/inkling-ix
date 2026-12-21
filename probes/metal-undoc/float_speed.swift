import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_tanh(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid & 1023] * 0.001f;
  float acc = 0.0f;
  for (int i = 0; i < 512; ++i) { acc += tanh(v + float(i) * 0.001f); }
  out[gid] = acc;
}
kernel void k_exp(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid & 1023] * 0.001f;
  float acc = 0.0f;
  for (int i = 0; i < 512; ++i) { acc += exp(v + float(i) * 0.001f); }
  out[gid] = acc;
}
"""
let q = dev.makeCommandQueue()!
let N = 16384
var x = [Float](repeating: 0, count: 1024)
for i in 0..<1024 { x[i] = Float(i) * 0.01 }
let xb = dev.makeBuffer(bytes: x, length: 1024*4, options: .storageModeShared)!
let ob = dev.makeBuffer(length: N*4, options: .storageModeShared)!
for (name, fp) in [("fast", MTLMathFloatingPointFunctions.fast), ("precise", MTLMathFloatingPointFunctions.precise)] {
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0; opts.mathFloatingPointFunctions = fp
  let lib = try! dev.makeLibrary(source: src, options: opts)
  for kname in ["k_tanh", "k_exp"] {
    let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: kname)!)
    let cb = q.makeCommandBuffer()!
    let reps = 5
    for _ in 0..<reps {
      let e = cb.makeComputeCommandEncoder()!
      e.setComputePipelineState(pipe); e.setBuffer(xb, offset:0, index:0); e.setBuffer(ob, offset:0, index:1)
      e.dispatchThreadgroups(MTLSize(width: N/256, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 256, height:1, depth:1))
      e.endEncoding()
    }
    cb.commit(); cb.waitUntilCompleted()
    let dt = cb.gpuEndTime - cb.gpuStartTime
    let ops = Double(N) * 512.0 * Double(reps)
    print(String(format: "FLOATSPEED %@ %@ gpu_ms=%.3f Gelem_per_s=%.2f", name, kname, dt*1000, ops/dt/1e9))
  }
}
