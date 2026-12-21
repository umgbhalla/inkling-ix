import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
#define DEF_MMA(NAME, TY) \\
kernel void NAME(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { \\
  simdgroup_matrix<TY, 8, 8> a = make_filled_simdgroup_matrix<TY, 8, 8>((TY)(1.0f)); \\
  simdgroup_matrix<TY, 8, 8> b = make_filled_simdgroup_matrix<TY, 8, 8>((TY)(0.5f)); \\
  simdgroup_matrix<float, 8, 8> c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f); \\
  simdgroup_matrix<float, 8, 8> c1 = make_filled_simdgroup_matrix<float, 8, 8>(1.0f); \\
  simdgroup_matrix<float, 8, 8> c2 = make_filled_simdgroup_matrix<float, 8, 8>(2.0f); \\
  simdgroup_matrix<float, 8, 8> c3 = make_filled_simdgroup_matrix<float, 8, 8>(3.0f); \\
  for (int i = 0; i < 1024; ++i) { \\
    simdgroup_multiply_accumulate(c0, a, b, c0); \\
    simdgroup_multiply_accumulate(c1, a, b, c1); \\
    simdgroup_multiply_accumulate(c2, a, b, c2); \\
    simdgroup_multiply_accumulate(c3, a, b, c3); \\
  } \\
  out[gid] = c0.thread_elements()[0] + c1.thread_elements()[0] + c2.thread_elements()[0] + c3.thread_elements()[0]; \\
}
DEF_MMA(k_bf16, bfloat)
DEF_MMA(k_half, half)
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let threads = 131072
let outb = dev.makeBuffer(length: threads*4, options: .storageModeShared)!
for kname in ["k_bf16", "k_half"] {
  let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: kname)!)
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
  _ = run(1)
  var ts: [Double] = []
  let reps = 10
  for _ in 0..<3 { ts.append(run(reps)) }
  let secs = ts.sorted()[1]
  let flops = Double(threads/32) * 4.0 * 1024.0 * 1024.0 * Double(reps)
  _ = run(1)
  let val = outb.contents().bindMemory(to: Float.self, capacity: 1)[0]
  print(String(format: "BFLOAT_MMA %@ threads=%d TFLOPS=%.2f out0=%.1f (expect 2054)", kname, threads, flops/secs/1e12, val))
}
