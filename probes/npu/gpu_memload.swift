import Foundation
import Metal
setbuf(stdout, nil)
// Usage: gpu_memload <seconds> [buffer_MB]
let dur = CommandLine.arguments.count > 1 ? (Double(CommandLine.arguments[1]) ?? 5.0) : 5.0
let mb = CommandLine.arguments.count > 2 ? (Int(CommandLine.arguments[2]) ?? 1024) : 1024
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_read(device const float4* in [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
  float4 acc = float4(0.0f);
  for (uint i = gid; i < n4; i += total) acc += in[i];
  out[gid] = acc.x + acc.y + acc.z + acc.w;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_read")!)
let sz = mb * 1024 * 1024
let n4 = UInt32(sz / 16)
let a = dev.makeBuffer(length: sz, options: .storageModeShared)!
memset(a.contents(), 1, sz)
let scratch = dev.makeBuffer(length: 2048*256*4, options: .storageModeShared)!
func run() -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(a, offset:0, index:0); e.setBuffer(scratch, offset:0, index:1)
  var n = n4; e.setBytes(&n, length: 4, index: 2)
  e.dispatchThreadgroups(MTLSize(width: 2048, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 256, height:1, depth:1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return cb.gpuEndTime - cb.gpuStartTime
}
_ = run()
let t0 = CFAbsoluteTimeGetCurrent(); var totalT = 0.0; var passes = 0
while CFAbsoluteTimeGetCurrent() - t0 < dur { totalT += run(); passes += 1 }
let gbps = Double(sz) * Double(passes) / totalT / 1e9
print(String(format: "gpu_memload MB=%d passes=%d avg_GBps=%.1f", mb, passes, gbps))
