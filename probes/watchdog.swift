import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_spin(device uint* out [[buffer(0)]], constant ulong& iters [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float acc = float(gid) * 0.001f;
  for (ulong i = 0; i < iters; ++i) { acc = fma(acc, 1.0000001f, 0.0000001f); }
  if (gid == 0) out[0] = uint(acc);
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_spin")!)
let outb = dev.makeBuffer(length: 16, options: .storageModeShared)!
let secsArg = CommandLine.arguments.count > 1 ? Double(CommandLine.arguments[1]) ?? 1.0 : 1.0
// calibrate iterations/sec with a 50ms run
func run(_ iters: UInt64) -> (Double, String?) {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
  var it = iters; e.setBytes(&it, length: 8, index: 1)
  e.dispatchThreadgroups(MTLSize(width: 1, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 32, height:1, depth:1))
  e.endEncoding()
  let t0 = CFAbsoluteTimeGetCurrent()
  cb.commit(); cb.waitUntilCompleted()
  let wall = CFAbsoluteTimeGetCurrent() - t0
  return (wall, cb.error?.localizedDescription)
}
let (w0, e0) = run(2_000_000)
print("calib wall=\(w0)s err=\(String(describing: e0))")
let rate = 2_000_000.0 / max(w0, 1e-6)
let target = secsArg
let iters = UInt64(rate * target)
print("target=\(target)s iters=\(iters)")
let (w, err) = run(iters)
print("result wall=\(w)s err=\(String(describing: err))")
