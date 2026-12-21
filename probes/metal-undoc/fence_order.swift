import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void writer(device uint *a [[buffer(0)]], constant uint &v [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  a[gid] = v + gid;
}
kernel void reader(device const uint *a [[buffer(0)]], device uint *out [[buffer(1)]], constant uint &pair [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  uint s = 0;
  for (uint i = 0; i < 256; ++i) s += a[i];
  if (gid == 0) out[pair] = s;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pw = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "writer")!)
let pr = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "reader")!)
let q = dev.makeCommandQueue()!
let a = dev.makeBuffer(length: 256 * 4, options: .storageModeShared)!
let out = dev.makeBuffer(length: 4096 * 4, options: .storageModeShared)!
let fence = dev.makeFence()!
let N = 2000
func run(_ mode: Int) -> Int {
  let cb = q.makeCommandBuffer()!
  let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
  let e = cb.makeComputeCommandEncoder(descriptor: pass)!
  var v: UInt32 = 10
  for p in 0..<N {
    e.setComputePipelineState(pw); e.setBuffer(a, offset: 0, index: 0)
    var vv = v; e.setBytes(&vv, length: 4, index: 1)
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    if mode == 1 { e.memoryBarrier(scope: .buffers) }
    else if mode == 2 { e.updateFence(fence); e.waitForFence(fence) }
    e.setComputePipelineState(pr); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
    var pp = UInt32(p); e.setBytes(&pp, length: 4, index: 2)
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    if mode == 1 { e.memoryBarrier(scope: .buffers) }
    else if mode == 2 { e.updateFence(fence); e.waitForFence(fence) }
    v += 1
  }
  e.endEncoding()
  cb.commit(); cb.waitUntilCompleted()
  let p = out.contents().bindMemory(to: UInt32.self, capacity: N)
  var bad = 0
  for i in 0..<N {
    let v = UInt32(10 + i)
    let want = 256 * v + (0 + 255) * 256 / 2
    if p[i] != want { bad += 1 }
  }
  return bad
}
for m in 0...2 { let b = run(m); print("FENCE mode=\(m) bad=\(b)/\(N)") }
