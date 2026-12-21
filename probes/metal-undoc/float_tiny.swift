import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_tanh(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid];
  out[gid] = tanh(v);
}
"""
let q = dev.makeCommandQueue()!
let vals: [Float] = [1e-38,1e-30,1e-20,1e-10,1e-8,1e-6,1e-5,1e-3]
let nb = dev.makeBuffer(bytes: vals, length: vals.count*4, options: .storageModeShared)!
let ob = dev.makeBuffer(length: vals.count*4, options: .storageModeShared)!
for (name, fp) in [("fast", MTLMathFloatingPointFunctions.fast), ("precise", MTLMathFloatingPointFunctions.precise)] {
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0; opts.mathFloatingPointFunctions = fp
  let lib = try! dev.makeLibrary(source: src, options: opts)
  let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_tanh")!)
  let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(nb, offset:0, index:0); e.setBuffer(ob, offset:0, index:1)
  e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let o = ob.contents().bindMemory(to: Float.self, capacity: vals.count)
  var s = "TINY \(name):"
  for i in 0..<vals.count { s += String(format: " %g->0x%08x(%g)", vals[i], o[i].bitPattern, o[i]) }
  print(s)
}
