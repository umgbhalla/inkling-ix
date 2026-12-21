import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
#define DEF(NAME, EXPR) kernel void NAME(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) { float v = x[gid & 1023]; float acc = 0.0f; for (int i = 0; i < 512; ++i) { float t = v + float(i) * 0.001f; acc += (EXPR); } out[gid] = acc; }
DEF(k_exp, exp(t))
DEF(k_tanh, tanh(t))
DEF(k_rsqrt, rsqrt(t))
DEF(k_log, log(t))
DEF(k_sigmoid, 1.0f / (1.0f + exp(-t)))
kernel void k_tanh_precise_ns(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) { float v = x[gid & 1023]; float acc = 0.0f; for (int i = 0; i < 512; ++i) { float t = v + float(i) * 0.001f; acc += metal::precise::tanh(t); } out[gid] = acc; }
kernel void k_one(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) { float v = x[gid & 1023]; out[gid] = tanh(v); }
kernel void k_one_prec(device const float* x [[buffer(0)]], device float* out [[buffer(1)]], uint gid [[thread_position_in_grid]]) { float v = x[gid & 1023]; out[gid] = metal::precise::tanh(v); }
"""
let q = dev.makeCommandQueue()!
let N = 16384
var x = [Float](repeating: 0, count: 1024)
for i in 0..<1024 { x[i] = 0.001 + Float(i) * 0.01 }
let xb = dev.makeBuffer(bytes: x, length: 1024*4, options: .storageModeShared)!
let ob = dev.makeBuffer(length: N*4, options: .storageModeShared)!
let fnames = ["k_exp","k_tanh","k_rsqrt","k_log","k_sigmoid","k_tanh_precise_ns"]
let refs: [(String,(Double)->Double)] = [("exp",exp),("tanh",tanh),("rsqrt",{1.0/sqrt($0)}),("log",log),("sigmoid",{1.0/(1.0+exp(-$0))}),("tanh",tanh)]
for (modeName, fp) in [("fast", MTLMathFloatingPointFunctions.fast), ("precise", MTLMathFloatingPointFunctions.precise)] {
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0; opts.mathFloatingPointFunctions = fp
  let lib = try! dev.makeLibrary(source: src, options: opts)
  for (_, kn) in fnames.enumerated() {
    if modeName == "fast" && kn == "k_tanh_precise_ns" { /* run mixed only once under fast */ }
    if modeName == "precise" && kn == "k_tanh_precise_ns" { continue }
    let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: kn)!)
    // timing
    func runTiming(_ reps: Int) -> Double {
      let cb = q.makeCommandBuffer()!
      for _ in 0..<reps {
        let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipe); e.setBuffer(xb, offset:0, index:0); e.setBuffer(ob, offset:0, index:1)
        e.dispatchThreadgroups(MTLSize(width: N/256, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:256, height:1, depth:1)); e.endEncoding()
      }
      cb.commit(); cb.waitUntilCompleted(); return cb.gpuEndTime - cb.gpuStartTime
    }
    _ = runTiming(1)
    var ts: [Double] = []
    for _ in 0..<3 { ts.append(runTiming(5)) }
    let secs = ts.sorted()[1]
    let gelem = Double(N)*512.0*5.0/secs/1e9
    // ULP on single-op kernel
    let one = (kn == "k_tanh" || kn == "k_tanh_precise_ns") ? "k_one_prec" : "k_one"
    _ = one
    print(String(format: "MATHTAX %@ %@ Gelem_per_s=%.2f", modeName, kn, gelem))
  }
}
// ULP check for tanh with default options vs precise namespace
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let tfun: (Double)->Double = { tanh($0) }
for (name, kn, fn) in [("fast_tanh","k_one",tfun),("precise_ns_tanh","k_one_prec",tfun)] {
  let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: kn)!)
  let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(xb, offset:0, index:0); e.setBuffer(ob, offset:0, index:1)
  e.dispatchThreadgroups(MTLSize(width: 1, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:1024, height:1, depth:1)); e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let o = ob.contents().bindMemory(to: Float.self, capacity: 1024)
  var maxUlp = 0, sum = 0, n = 0
  for i in 0..<1024 {
    let ref = Float(fn(Double(x[i])))
    if ref.isFinite && ref != 0 { let u = abs(Int64(o[i].bitPattern) - Int64(ref.bitPattern)); if u > Int64(maxUlp) { maxUlp = Int(u) }; sum += Int(min(u,100000)); n += 1 }
  }
  print(String(format: "MATHULP %@ max_ulp=%d mean=%.2f", name, maxUlp, Double(sum)/Double(max(n,1))))
}
