import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
#pragma clang fp contract(off)
kernel void k_off(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* c [[buffer(2)]], device float* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  out[gid] = a[gid] * b[gid] + c[gid];
}
"""
let q = dev.makeCommandQueue()!
let N = 1024
var a = [Float](repeating: 0, count: N), b = [Float](repeating: 0, count: N), c = [Float](repeating: 0, count: N)
for i in 0..<N { a[i] = 1.0000001 + Float(i)*1e-7; b[i] = 0.9999999 + Float(i)*1e-7; c[i] = -Float(i)*1e-7 }
let ab = dev.makeBuffer(bytes: a, length: N*4, options: .storageModeShared)!
let bb = dev.makeBuffer(bytes: b, length: N*4, options: .storageModeShared)!
let cb = dev.makeBuffer(bytes: c, length: N*4, options: .storageModeShared)!
let ob = dev.makeBuffer(length: N*4, options: .storageModeShared)!
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_off")!)
let cb1 = q.makeCommandBuffer()!; let e = cb1.makeComputeCommandEncoder()!
e.setComputePipelineState(pipe); e.setBuffer(ab, offset:0, index:0); e.setBuffer(bb, offset:0, index:1); e.setBuffer(cb, offset:0, index:2); e.setBuffer(ob, offset:0, index:3)
e.dispatchThreadgroups(MTLSize(width:N/32,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)); e.endEncoding(); cb1.commit(); cb1.waitUntilCompleted()
let o = ob.contents().bindMemory(to: Float.self, capacity: N)
var fma = 0, sep = 0
for i in 0..<N {
  let refFma = Float(Double(a[i])*Double(b[i]) + Double(c[i]))
  let refSep = Float(Float(a[i]*b[i]) + c[i])
  if o[i].bitPattern == refFma.bitPattern { fma += 1 }
  if o[i].bitPattern == refSep.bitPattern { sep += 1 }
}
print("CONTRACT pragma_off fmaMatch=\(fma)/\(N) separateMatch=\(sep)/\(N)")
