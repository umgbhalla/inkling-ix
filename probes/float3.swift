import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_unary(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid];
  out[gid] = exp(v);
  out[gid + 1024] = tanh(v);
  out[gid + 2048] = rsqrt(v);
  out[gid + 3072] = log(v);
  out[gid + 4096] = sin(v);
}
"""
let src2 = """
#include <metal_stdlib>
using namespace metal;
kernel void k_fma(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* c [[buffer(2)]], device float* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  out[gid] = a[gid] * b[gid] + c[gid];
}
"""
let q = dev.makeCommandQueue()!
let N = 1024
func fbits(_ f: Float) -> UInt32 { f.bitPattern }
let xs: [Float] = [0.001, 0.1, 0.5, 1.0, 2.0, 3.14159, 10.0, 100.0, 1000.0]
var x = [Float](repeating: 0, count: N)
for i in 0..<N { x[i] = xs[i % xs.count] * (1.0 + Float(i) * 0.0001) }
let xb = dev.makeBuffer(bytes: x, length: N*4, options: .storageModeShared)!
let uout = dev.makeBuffer(length: N*4*5, options: .storageModeShared)!
let fns: [(String, (Double)->Double)] = [("exp", exp), ("tanh", tanh), ("rsqrt", { 1.0/sqrt($0) }), ("log", log), ("sin", sin)]
for mode in [MTLMathMode.safe, .relaxed, .fast] {
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0; opts.mathMode = mode
  let lib = try! dev.makeLibrary(source: src, options: opts)
  let pU = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_unary")!)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pU); e.setBuffer(xb, offset:0, index:0); e.setBuffer(uout, offset:0, index:1)
  e.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let uo = uout.contents().bindMemory(to: Float.self, capacity: N*5)
  var line = "mathMode=\(mode.rawValue)"
  for (k, fn) in fns.enumerated() {
    var maxUlp = 0; var sumUlp = 0; var n = 0
    for i in 0..<N {
      let ref = Float(fns[k].1(Double(x[i])))
      let got = uo[k*N + i]
      if ref.isFinite && got.isFinite && ref != 0 {
        let ulp = abs(Int64(fbits(got)) - Int64(fbits(ref)))
        if ulp > Int64(maxUlp) { maxUlp = Int(ulp) }
        sumUlp += Int(min(ulp, 100000)); n += 1
      }
    }
    line += String(format: " %@=max%d/mean%.2f", fn.0, maxUlp, Double(sumUlp)/Double(max(n,1)))
  }
  print(line)
  // fma contraction per mode
  let lib2 = try! dev.makeLibrary(source: src2, options: opts)
  let pF = try! dev.makeComputePipelineState(function: lib2.makeFunction(name: "k_fma")!)
  var a = [Float](repeating: 0, count: N), b = [Float](repeating: 0, count: N), c = [Float](repeating: 0, count: N)
  for i in 0..<N { a[i] = 1.0000001 + Float(i)*1e-7; b[i] = 0.9999999 + Float(i)*1e-7; c[i] = -Float(i)*1e-7 }
  let ab = dev.makeBuffer(bytes: a, length: N*4, options: .storageModeShared)!
  let bb = dev.makeBuffer(bytes: b, length: N*4, options: .storageModeShared)!
  let cb_ = dev.makeBuffer(bytes: c, length: N*4, options: .storageModeShared)!
  let outb = dev.makeBuffer(length: N*4, options: .storageModeShared)!
  let cb3 = q.makeCommandBuffer()!
  let e3 = cb3.makeComputeCommandEncoder()!
  e3.setComputePipelineState(pF); e3.setBuffer(ab, offset:0, index:0); e3.setBuffer(bb, offset:0, index:1); e3.setBuffer(cb_, offset:0, index:2); e3.setBuffer(outb, offset:0, index:3)
  e3.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e3.endEncoding(); cb3.commit(); cb3.waitUntilCompleted()
  let o = outb.contents().bindMemory(to: Float.self, capacity: N)
  var fmaCount = 0
  for i in 0..<N {
    let fmaBits = Float(Double(a[i])*Double(b[i]) + Double(c[i])).bitPattern
    if o[i].bitPattern == fmaBits { fmaCount += 1 }
  }
  print("  mul+add contracted_to_fma=\(fmaCount)/\(N)")
}
