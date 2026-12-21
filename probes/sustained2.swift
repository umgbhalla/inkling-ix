import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_mma(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  simdgroup_matrix<half, 8, 8> a = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
  simdgroup_matrix<half, 8, 8> b = make_filled_simdgroup_matrix<half, 8, 8>(0.5h);
  simdgroup_matrix<half, 8, 8> c0 = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
  simdgroup_matrix<half, 8, 8> c1 = make_filled_simdgroup_matrix<half, 8, 8>(1.0h);
  simdgroup_matrix<half, 8, 8> c2 = make_filled_simdgroup_matrix<half, 8, 8>(2.0h);
  simdgroup_matrix<half, 8, 8> c3 = make_filled_simdgroup_matrix<half, 8, 8>(3.0h);
  for (int i = 0; i < 1024; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    simdgroup_multiply_accumulate(c3, a, b, c3);
  }
  out[gid] = float(c0.thread_elements()[0] + c1.thread_elements()[0] + c2.thread_elements()[0] + c3.thread_elements()[0]);
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_mma")!)
let q = dev.makeCommandQueue()!
let threads = 131072
let outb = dev.makeBuffer(length: threads*4, options: .storageModeShared)!
func run(_ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  for _ in 0..<reps {
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
    e.dispatchThreadgroups(MTLSize(width: threads/128, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:128, height:1, depth:1))
    e.endEncoding()
  }
  cb.commit(); cb.waitUntilCompleted()
  return cb.gpuEndTime - cb.gpuStartTime
}
_ = run(20)
let flopsPerRep = Double(threads/32) * 4.0 * 1024.0 * 1024.0
let start = CFAbsoluteTimeGetCurrent()
var samples: [Double] = []
while CFAbsoluteTimeGetCurrent() - start < 30.0 {
  let reps = 200
  let secs = run(reps)
  let elapsed = CFAbsoluteTimeGetCurrent() - start
  let tf = flopsPerRep * Double(reps) / secs / 1e12
  samples.append(tf)
  if samples.count % 4 == 1 { print(String(format: "t=%.1fs TFLOPS=%.2f", elapsed, tf)) }
}
let sorted = samples.sorted()
let first = samples.prefix(5).reduce(0,+)/5
let last = samples.suffix(5).reduce(0,+)/5
print(String(format: "SUMMARY n=%d first5_mean=%.2f last5_mean=%.2f median=%.2f p10=%.2f p90=%.2f", samples.count, first, last, sorted[sorted.count/2], sorted[sorted.count/10], sorted[sorted.count*9/10]))
