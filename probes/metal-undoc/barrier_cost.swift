import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device uint *out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  if (gid == 9999999u) out[0] = gid;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let q = dev.makeCommandQueue()!
let out = dev.makeBuffer(length: 16, options: .storageModeShared)!
let fence = dev.makeFence()!
let N = 800
// mode 0 none, 1 global memoryBarrier, 2 memoryBarrier(resources), 3 update/wait fence
func run(_ mode: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
  let e = cb.makeComputeCommandEncoder(descriptor: pass)!
  e.setComputePipelineState(pipe)
  e.setBuffer(out, offset: 0, index: 0)
  for _ in 0..<N {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    if mode == 1 { e.memoryBarrier(scope: .buffers) }
    else if mode == 2 { e.memoryBarrier(resources: [out]) }
    else if mode == 3 { e.updateFence(fence); e.waitForFence(fence) }
  }
  e.endEncoding()
  let t0 = CFAbsoluteTimeGetCurrent()
  cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(N)
}
for m in 0...3 { _ = run(m) }
var a: [Double] = []
for _ in 0..<3 {
  for m in 0...3 { a.append(run(m)) }
}
for m in 0...3 {
  let v = a.enumerated().filter { $0.offset % 4 == m }.map { $0.element }.sorted()
  print(String(format: "BARRIER mode=%d gpu_per_dispatch_us=%.3f", m, v[v.count/2]))
}
