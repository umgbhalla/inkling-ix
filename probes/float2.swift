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
  out[gid + 5120] = v * 1e-30f;
}
kernel void k_tanh(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid];
  out[gid] = tanh(v);
  out[gid + 1024] = 1.0f / (1.0f + exp(-v));
  out[gid + 2048] = exp(v);
  out[gid + 3072] = pow(v, 0.5f);
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let pU = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_unary")!)
let N = 1024
func fbits(_ f: Float) -> UInt32 { f.bitPattern }
let xs: [Float] = [0.001, 0.1, 0.5, 1.0, 2.0, 3.14159, 10.0, 100.0, 1000.0]
var x = [Float](repeating: 0, count: N)
for i in 0..<N { x[i] = xs[i % xs.count] * (1.0 + Float(i) * 0.0001) }
let xb = dev.makeBuffer(bytes: x, length: N*4, options: .storageModeShared)!
let uout = dev.makeBuffer(length: N*4*6, options: .storageModeShared)!
let cb = q.makeCommandBuffer()!
let e = cb.makeComputeCommandEncoder()!
e.setComputePipelineState(pU); e.setBuffer(xb, offset:0, index:0); e.setBuffer(uout, offset:0, index:1)
e.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
let uo = uout.contents().bindMemory(to: Float.self, capacity: N*6)
let fns: [(String, (Double)->Double)] = [("exp", exp), ("tanh", tanh), ("rsqrt", { 1.0/sqrt($0) }), ("log", log), ("sin", sin), ("mul1e-30", { $0 * 1e-30 })]
for (k, fn) in fns.enumerated() {
  var maxUlp = 0; var worst = 0.0; var sumUlp = 0; var n = 0
  for i in 0..<N {
    let ref = Float(fns[k].1(Double(x[i])))
    let got = uo[k*N + i]
    if ref.isFinite && got.isFinite && ref != 0 {
      let ulp = abs(Int64(fbits(got)) - Int64(fbits(ref)))
      if ulp > Int64(maxUlp) { maxUlp = Int(ulp); worst = Double(x[i]) }
      sumUlp += Int(min(ulp, 100000)); n += 1
    }
  }
  print(String(format: "unary %@ max_ulp=%d mean_ulp=%.2f worst_x=%g", fn.0, maxUlp, Double(sumUlp)/Double(max(n,1)), worst))
}
// tiny tanh values
let tv: [Float] = [1e-38, 1e-30, 1e-20, 1e-10, 1e-5, 1e-3]
var tx = [Float](repeating: 0, count: N)
for i in 0..<N { tx[i] = tv[i % tv.count] }
let txb = dev.makeBuffer(bytes: tx, length: N*4, options: .storageModeShared)!
let tout = dev.makeBuffer(length: N*4*4, options: .storageModeShared)!
let pT = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_tanh")!)
let cb2 = q.makeCommandBuffer()!
let e2 = cb2.makeComputeCommandEncoder()!
e2.setComputePipelineState(pT); e2.setBuffer(txb, offset:0, index:0); e2.setBuffer(tout, offset:0, index:1)
e2.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
let to = tout.contents().bindMemory(to: Float.self, capacity: N*4)
for (j, v) in tv.enumerated() {
  let idx = j
  print(String(format: "tiny x=%g tanh=0x%08x(%g) sigmoid=0x%08x exp=0x%08x pow=0x%08x", v, fbits(to[idx]), to[idx], fbits(to[N+idx]), fbits(to[2*N+idx]), fbits(to[3*N+idx])))
}
