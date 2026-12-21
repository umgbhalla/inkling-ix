import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_fma(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]], device const float* c [[buffer(2)]], device float* out [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
  out[gid] = fma(a[gid], b[gid], c[gid]);
  out[gid + 1024] = a[gid] * b[gid] + c[gid];
}
kernel void k_unary(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float v = x[gid];
  out[gid] = exp(v);
  out[gid + 1024] = tanh(v);
  out[gid + 2048] = rsqrt(v);
  out[gid + 3072] = log(v);
  out[gid + 4096] = sin(v);
  out[gid + 5120] = v * 1e-30f;
}
kernel void k_denorm(device float* out [[buffer(0)]]) {
  float a = 1e-40f;
  float b = 1e-38f;
  out[0] = a;                 // input encoding
  out[1] = a * 1.0f;          // denormal survives multiply?
  out[2] = a + a;             // denormal add
  out[3] = b / 2.0f;          // denormal from normal divide
  out[4] = a == 0.0f ? 1.0f : 0.0f;
  float fma_v = fma(1.0000001f, 1.0000001f, -1.0f);
  float mul_add = 1.0000001f * 1.0000001f + (-1.0f);
  out[5] = fma_v;
  out[6] = mul_add;
  out[7] = (fma_v == mul_add) ? 1.0f : 0.0f;
}
kernel void k_simdsum(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  if (gid >= 32) return;
  float v = x[gid];
  float s = simd_sum(v);
  out[gid] = s;
}
"""
let lopts = MTLCompileOptions(); lopts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: lopts)
let q = dev.makeCommandQueue()!
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }

func fbits(_ f: Float) -> UInt32 { f.bitPattern }
func frombits(_ u: UInt32) -> Float { Float(bitPattern: u) }

// FMA test
let N = 1024
var a = [Float](repeating: 0, count: N), b = [Float](repeating: 0, count: N), c = [Float](repeating: 0, count: N)
for i in 0..<N { a[i] = 1.0000001 + Float(i) * 1e-7; b[i] = 0.9999999 + Float(i) * 1e-7; c[i] = -Float(i) * 1e-7 }
let ab = dev.makeBuffer(bytes: a, length: N*4, options: .storageModeShared)!
let bb = dev.makeBuffer(bytes: b, length: N*4, options: .storageModeShared)!
let cb_ = dev.makeBuffer(bytes: c, length: N*4, options: .storageModeShared)!
let outb = dev.makeBuffer(length: N*4*2, options: .storageModeShared)!
let pFma = pipe("k_fma")
let cb1 = q.makeCommandBuffer()!
let e1 = cb1.makeComputeCommandEncoder()!
e1.setComputePipelineState(pFma); e1.setBuffer(ab, offset:0, index:0); e1.setBuffer(bb, offset:0, index:1); e1.setBuffer(cb_, offset:0, index:2); e1.setBuffer(outb, offset:0, index:3)
e1.dispatchThreadgroups(MTLSize(width: 32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e1.endEncoding()
cb1.commit(); cb1.waitUntilCompleted()
let out = outb.contents().bindMemory(to: Float.self, capacity: N*2)
var fmaEqFma = 0, mulAddEqMulAdd = 0
for i in 0..<N {
  let exact = Double(a[i]) * Double(b[i]) + Double(c[i])
  let fmaBits = fbits(Float(exact))
  let sepBits = fbits(Float(Double(Float(a[i]*b[i])) + Double(c[i])))
  if fbits(out[i]) == fmaBits { fmaEqFma += 1 }
  if fbits(out[i+N]) == sepBits { mulAddEqMulAdd += 1 }
}
print("fma_kernel_matches_cpu_fma=\(fmaEqFma)/\(N) separate_matches=\(mulAddEqMulAdd)/\(N)")
// denorm test
let dout = dev.makeBuffer(length: 8*4, options: .storageModeShared)!
let pD = pipe("k_denorm")
let cb2 = q.makeCommandBuffer()!
let e2 = cb2.makeComputeCommandEncoder()!
e2.setComputePipelineState(pD); e2.setBuffer(dout, offset:0, index:0)
e2.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)); e2.endEncoding()
cb2.commit(); cb2.waitUntilCompleted()
let dv = dout.contents().bindMemory(to: Float.self, capacity: 8)
let names = ["denorm_input","denorm_mul1","denorm_add","normal_div2","denorm_is_zero","fma(1+1e-7,1+1e-7,-1)","mul+add","fma_eq_muladd"]
for i in 0..<8 { print("denorm \(names[i]) bits=0x\(String(fbits(dv[i]), radix:16)) val=\(dv[i])") }

// unary precision
var x = [Float](repeating: 0, count: N)
let xs: [Float] = [0.001, 0.1, 0.5, 1.0, 2.0, 3.14159, 10.0, 100.0, 1000.0, 1e-30, 1e30]
for i in 0..<N { x[i] = xs[i % xs.count] * (1.0 + Float(i) * 0.0001) }
let xb = dev.makeBuffer(bytes: x, length: N*4, options: .storageModeShared)!
let uout = dev.makeBuffer(length: N*4*6, options: .storageModeShared)!
let pU = pipe("k_unary")
let cb3 = q.makeCommandBuffer()!
let e3 = cb3.makeComputeCommandEncoder()!
e3.setComputePipelineState(pU); e3.setBuffer(xb, offset:0, index:0); e3.setBuffer(uout, offset:0, index:1)
e3.dispatchThreadgroups(MTLSize(width: N/32, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:32, height:1, depth:1)); e3.endEncoding()
cb3.commit(); cb3.waitUntilCompleted()
let uo = uout.contents().bindMemory(to: Float.self, capacity: N*6)
let fns: [(String, (Double)->Double)] = [("exp", exp), ("tanh", tanh), ("rsqrt", { 1.0/sqrt($0) }), ("log", log), ("sin", sin), ("mul1e-30", { $0 * 1e-30 })]
for (k, fn) in fns.enumerated() {
  var maxUlp = 0; var worst = 0.0; var sumUlp = 0
  var n = 0
  for i in 0..<N {
    let ref = Float(fns[k].1(Double(x[i])))
    let got = uo[k*N + i]
    if ref.isFinite && got.isFinite && ref != 0 {
      let ulp = abs(Int64(fbits(got)) - Int64(fbits(ref)))
      if ulp > Int64(maxUlp) { maxUlp = Int(ulp); worst = Double(x[i]) }
      sumUlp += Int(min(ulp, 100000))
      n += 1
    }
  }
  print(String(format: "unary %@ max_ulp=%d mean_ulp=%.2f worst_x=%g", fns[k].0, maxUlp, Double(sumUlp)/Double(max(n,1)), worst))
}
// simd_sum order test: crafted cancellation
var sv = [Float](repeating: 0, count: 32)
for i in 0..<32 { sv[i] = (i == 0 ? 1e8 : (i == 1 ? 1e8 : Float(i) * 0.1)) }
let svb = dev.makeBuffer(bytes: sv, length: 32*4, options: .storageModeShared)!
let sout = dev.makeBuffer(length: 32*4, options: .storageModeShared)!
let pS = pipe("k_simdsum")
let cb4 = q.makeCommandBuffer()!
let e4 = cb4.makeComputeCommandEncoder()!
e4.setComputePipelineState(pS); e4.setBuffer(svb, offset:0, index:0); e4.setBuffer(sout, offset:0, index:1)
e4.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)); e4.endEncoding()
cb4.commit(); cb4.waitUntilCompleted()
let so = sout.contents().bindMemory(to: Float.self, capacity: 32)
print("simd_sum results bits: " + (0..<4).map{ String(fbits(so[$0]), radix:16) }.joined(separator: ","))
