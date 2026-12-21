// Throughput of exp variants vs fma on the M4 Max GPU, plus bf16 simdgroup MMA.
// Answers: how expensive is softmax's exp relative to matmul (the FlashAttention-3 question).
import Metal
import Foundation
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let ITERS = 4096
func kern(_ name: String, _ T: String, _ f: String) -> String {
  // f is an expression in X; 8 independent chains per thread
  let vars = ["a","b","c","d","e","g","h","k"]
  let body = vars.map { v in "\(v) = " + f.replacingOccurrences(of: "X", with: v) + ";" }.joined(separator: " ")
  let decl = vars.enumerated().map { (i, v) in "\(v) = \(T)(float(gid & 7) * -0.001f - \(Double(i) * 0.05))" }.joined(separator: ", ")
  return """
kernel void \(name)(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  \(T) \(decl);
  for (int i = 0; i < \(ITERS); i++) { \(body) }
  out[gid] = float(a + b + c + d + e + g + h + k);
}
"""
}
var src = "#include <metal_stdlib>\nusing namespace metal;\n"
let ops: [(String, String, String)] = [
  ("fma_f32", "float", "fma(X, 0.999f, 0.0001f)"),
  ("fma_f16", "half", "fma(X, 0.999h, 0.0001h)"),
  ("exp_precise", "float", "precise::exp(X - 1.0f)"),
  ("exp_fast", "float", "fast::exp(X - 1.0f)"),
  ("exp2_fast", "float", "fast::exp2(X - 1.0f)"),
  ("exp2_precise", "float", "precise::exp2(X - 1.0f)"),
  ("exp_f16", "half", "exp(X - 1.0h)"),
  ("rcp_fast", "float", "fast::divide(1.0f, X + 2.0f)"),
]
for (n, t, b) in ops { src += kern(n, t, b) }
src += """
kernel void mma_bf16(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  // operands reloaded from threadgroup memory every step so the product cannot be hoisted
  threadgroup bfloat tgA[64 * 8]; threadgroup float tg[64];
  for (uint i = lid; i < 64 * 8; i += 256) tgA[i] = bfloat(float((i * 7 + gid) & 15) * 0.001f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_bfloat8x8 A, B;
  simdgroup_float8x8 C0(0), C1(0), C2(0), C3(0), C4(0), C5(0), C6(0), C7(0);
  for (int i = 0; i < 1024; i++) {
    simdgroup_load(A, tgA + (i & 7) * 64, 8); simdgroup_load(B, tgA + ((i + 3) & 7) * 64, 8);
    simdgroup_multiply_accumulate(C0, A, B, C0); simdgroup_multiply_accumulate(C1, B, A, C1);
    simdgroup_multiply_accumulate(C2, A, A, C2); simdgroup_multiply_accumulate(C3, B, B, C3);
    simdgroup_multiply_accumulate(C4, A, B, C4); simdgroup_multiply_accumulate(C5, B, A, C5);
    simdgroup_multiply_accumulate(C6, A, A, C6); simdgroup_multiply_accumulate(C7, B, B, C7);
  }
  simdgroup_float8x8 S;
  simdgroup_multiply_accumulate(S, A, B, C0); simdgroup_multiply_accumulate(S, A, B, C1); simdgroup_multiply_accumulate(S, A, B, C2); simdgroup_multiply_accumulate(S, A, B, C3);
  simdgroup_multiply_accumulate(S, A, B, C4); simdgroup_multiply_accumulate(S, A, B, C5); simdgroup_multiply_accumulate(S, A, B, C6); simdgroup_multiply_accumulate(S, A, B, C7);
  if (lid < 32) { simdgroup_store(S, tg, 8); }
  out[gid] = tg[lid & 63];
}
kernel void mma_f16(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]], uint lid [[thread_index_in_threadgroup]]) {
  // operands reloaded from threadgroup memory every step so the product cannot be hoisted
  threadgroup half tgA[64 * 8]; threadgroup float tg[64];
  for (uint i = lid; i < 64 * 8; i += 256) tgA[i] = half(float((i * 7 + gid) & 15) * 0.001f);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_half8x8 A, B;
  simdgroup_float8x8 C0(0), C1(0), C2(0), C3(0), C4(0), C5(0), C6(0), C7(0);
  for (int i = 0; i < 1024; i++) {
    simdgroup_load(A, tgA + (i & 7) * 64, 8); simdgroup_load(B, tgA + ((i + 3) & 7) * 64, 8);
    simdgroup_multiply_accumulate(C0, A, B, C0); simdgroup_multiply_accumulate(C1, B, A, C1);
    simdgroup_multiply_accumulate(C2, A, A, C2); simdgroup_multiply_accumulate(C3, B, B, C3);
    simdgroup_multiply_accumulate(C4, A, B, C4); simdgroup_multiply_accumulate(C5, B, A, C5);
    simdgroup_multiply_accumulate(C6, A, A, C6); simdgroup_multiply_accumulate(C7, B, B, C7);
  }
  simdgroup_float8x8 S;
  simdgroup_multiply_accumulate(S, A, B, C0); simdgroup_multiply_accumulate(S, A, B, C1); simdgroup_multiply_accumulate(S, A, B, C2); simdgroup_multiply_accumulate(S, A, B, C3);
  simdgroup_multiply_accumulate(S, A, B, C4); simdgroup_multiply_accumulate(S, A, B, C5); simdgroup_multiply_accumulate(S, A, B, C6); simdgroup_multiply_accumulate(S, A, B, C7);
  if (lid < 32) { simdgroup_store(S, tg, 8); }
  out[gid] = tg[lid & 63];
}
"""
let opt = MTLCompileOptions(); opt.languageVersion = .version3_1
let lib = try! dev.makeLibrary(source: src, options: opt)
let threads = 40 * 1024 * 8   // plenty of waves for 40 cores
let buf = dev.makeBuffer(length: threads * 4, options: .storageModeShared)!
func run(_ name: String, _ opsPerThread: Double, _ unit: String) {
  let pso = try! dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
  var best = 1e9
  for _ in 0..<5 {
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pso); e.setBuffer(buf, offset: 0, index: 0)
    e.dispatchThreads(MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    best = min(best, cb.gpuEndTime - cb.gpuStartTime)
  }
  let rate = Double(threads) * opsPerThread / best
  print(String(format: "%@ time=%.3fms rate=%.1f %@", name, best * 1e3, rate / 1e9, unit))
}
for (n, _, _) in ops { run(n, Double(ITERS * 8), "Gop/s") }
// per simdgroup per iter: 8 MMAs of 8x8x8 = 8*1024 FLOP; per thread = 8*1024/32
// mma_bf16 / mma_f16 kernels report > 100 TFLOPS: the compiler removes work. UNTRUSTED, not run.
// bf16 MMA throughput stays open (GAP-ATT-06).
