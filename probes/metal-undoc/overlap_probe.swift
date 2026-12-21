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
let mma = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_mma")!)
let q1 = dev.makeCommandQueue()!, q2 = dev.makeCommandQueue()!
let threads = 131072
let outb = dev.makeBuffer(length: threads*4, options: .storageModeShared)!
let sz = 512 * 1024 * 1024
let srcB = dev.makeBuffer(length: sz, options: .storageModeShared)!
let dstB = dev.makeBuffer(length: sz, options: .storageModeShared)!
memset(srcB.contents(), 1, sz)
let MMA_REPS = 40, COPY_REPS = 20
func computeCB() -> MTLCommandBuffer {
  let cb = q1.makeCommandBuffer()!
  for _ in 0..<MMA_REPS {
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(mma); e.setBuffer(outb, offset:0, index:0)
    e.dispatchThreadgroups(MTLSize(width: threads/128, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:128, height:1, depth:1))
    e.endEncoding()
  }
  return cb
}
func copyCB() -> MTLCommandBuffer {
  let cb = q2.makeCommandBuffer()!
  for _ in 0..<COPY_REPS {
    let b = cb.makeBlitCommandEncoder()!
    b.copy(from: srcB, sourceOffset: 0, to: dstB, destinationOffset: 0, size: sz)
    b.endEncoding()
  }
  return cb
}
func timeSeq() -> Double {
  let t0 = CFAbsoluteTimeGetCurrent()
  let a = computeCB(); a.commit(); a.waitUntilCompleted()
  let b = copyCB(); b.commit(); b.waitUntilCompleted()
  return CFAbsoluteTimeGetCurrent()-t0
}
func timePar() -> Double {
  let t0 = CFAbsoluteTimeGetCurrent()
  let a = computeCB(); let b = copyCB()
  a.commit(); b.commit(); a.waitUntilCompleted(); b.waitUntilCompleted()
  return CFAbsoluteTimeGetCurrent()-t0
}
_ = timeSeq(); _ = timePar()
var s: [Double] = [], p: [Double] = []
for _ in 0..<3 { s.append(timeSeq()); p.append(timePar()) }
let sm = s.sorted()[1], pm = p.sorted()[1]
print(String(format: "OVERLAP seq_s=%.4f par_s=%.4f speedup=%.3f (MMA 40 reps + 20x512MB copy)", sm, pm, sm/pm))
