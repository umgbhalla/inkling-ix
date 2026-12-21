import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_gemm_f(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], uint sg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  simdgroup_matrix<float, 8, 8> a;
  simdgroup_matrix<float, 8, 8> b;
  simdgroup_matrix<float, 8, 8> c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_load(a, A + sg * 64, 8);
  simdgroup_load(b, B + sg * 64, 8);
  simdgroup_multiply_accumulate(c, a, b, c);
  simdgroup_store(c, C + sg * 64, 8);
}
kernel void k_gemm_h(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device half* C [[buffer(2)]], uint sg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_threadgroup]]) {
  simdgroup_matrix<half, 8, 8> a;
  simdgroup_matrix<half, 8, 8> b;
  simdgroup_matrix<half, 8, 8> c = make_filled_simdgroup_matrix<half, 8, 8>(0.0h);
  simdgroup_load(a, A + sg * 64, 8);
  simdgroup_load(b, B + sg * 64, 8);
  simdgroup_multiply_accumulate(c, a, b, c);
  simdgroup_store(c, C + sg * 64, 8);
}
kernel void k_peak_f(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  simdgroup_matrix<float, 8, 8> a;
  simdgroup_matrix<float, 8, 8> b;
  simdgroup_load(a, A, 8);
  simdgroup_load(b, B, 8);
  simdgroup_matrix<float, 8, 8> c0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_matrix<float, 8, 8> c1 = make_filled_simdgroup_matrix<float, 8, 8>(1.0f);
  simdgroup_matrix<float, 8, 8> c2 = make_filled_simdgroup_matrix<float, 8, 8>(2.0f);
  simdgroup_matrix<float, 8, 8> c3 = make_filled_simdgroup_matrix<float, 8, 8>(3.0f);
  for (int i = 0; i < 1024; ++i) {
    simdgroup_multiply_accumulate(c0, a, b, c0);
    simdgroup_multiply_accumulate(c1, a, b, c1);
    simdgroup_multiply_accumulate(c2, a, b, c2);
    simdgroup_multiply_accumulate(c3, a, b, c3);
  }
  C[gid] = c0.thread_elements()[0] + c1.thread_elements()[0] + c2.thread_elements()[0] + c3.thread_elements()[0];
}
kernel void k_peak_h(device const half* A [[buffer(0)]], device const half* B [[buffer(1)]], device float* C [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  simdgroup_matrix<half, 8, 8> a;
  simdgroup_matrix<half, 8, 8> b;
  simdgroup_load(a, A, 8);
  simdgroup_load(b, B, 8);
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
  C[gid] = float(c0.thread_elements()[0]) + float(c1.thread_elements()[0]) + float(c2.thread_elements()[0]) + float(c3.thread_elements()[0]);
}
"""
let lopts = MTLCompileOptions(); lopts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: lopts)
let q = dev.makeCommandQueue()!
let pF = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_gemm_f")!)
let pH = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_gemm_h")!)
let pPF = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_peak_f")!)
let pPH = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_peak_h")!)

func randmat(_ n: Int, seed: UInt64) -> [Float] {
  var s = seed; var out = [Float]()
  for _ in 0..<n { s = s &* 6364136223846793005 &+ 1442695040888963407; out.append(Float(Int64(s >> 33) % 1000 - 500) / 100.0) }
  return out
}
func toHalf(_ a: [Float]) -> [UInt16] { a.map { Float16($0).bitPattern } }
func fromHalf(_ a: [UInt16]) -> [Float] { a.map { Float(Float16(bitPattern: $0)) } }

let nmat = 16
var A = randmat(nmat*64, seed: 1), B = randmat(nmat*64, seed: 2)
let aB = dev.makeBuffer(bytes: A, length: nmat*64*4, options: .storageModeShared)!
let bB = dev.makeBuffer(bytes: B, length: nmat*64*4, options: .storageModeShared)!
let cB = dev.makeBuffer(length: nmat*64*4, options: .storageModeShared)!
func runGemm(_ pipe: MTLComputePipelineState, _ a: MTLBuffer, _ b: MTLBuffer, _ c: MTLBuffer) {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(a, offset:0, index:0); e.setBuffer(b, offset:0, index:1); e.setBuffer(c, offset:0, index:2)
  e.dispatchThreadgroups(MTLSize(width: nmat, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if cb.error != nil { print("gemm error \(cb.error!)") }
}
runGemm(pF, aB, bB, cB)
let cF = Array(UnsafeBufferPointer(start: cB.contents().bindMemory(to: Float.self, capacity: nmat*64), count: nmat*64))
var maxErrF = 0.0
for m in 0..<nmat {
  for r in 0..<8 { for c in 0..<8 {
    var sum = 0.0
    for k in 0..<8 { sum += Double(A[m*64 + r*8 + k]) * Double(B[m*64 + k*8 + c]) }
    maxErrF = max(maxErrF, abs(Double(cF[m*64 + r*8 + c]) - sum))
  } }
}
print(String(format: "gemm_float max_abs_err=%.3e", maxErrF))

let aH = dev.makeBuffer(bytes: toHalf(A), length: nmat*64*2, options: .storageModeShared)!
let bH = dev.makeBuffer(bytes: toHalf(B), length: nmat*64*2, options: .storageModeShared)!
let cH = dev.makeBuffer(length: nmat*64*2, options: .storageModeShared)!
runGemm(pH, aH, bH, cH)
let cHf = fromHalf(Array(UnsafeBufferPointer(start: cH.contents().bindMemory(to: UInt16.self, capacity: nmat*64), count: nmat*64)))
let Ah = fromHalf(toHalf(A)), Bh = fromHalf(toHalf(B))
var maxErrH = 0.0
for m in 0..<nmat {
  for r in 0..<8 { for c in 0..<8 {
    var sum = 0.0
    for k in 0..<8 { sum += Double(Ah[m*64 + r*8 + k]) * Double(Bh[m*64 + k*8 + c]) }
    maxErrH = max(maxErrH, abs(Double(cHf[m*64 + r*8 + c]) - sum))
  } }
}
print(String(format: "gemm_half max_abs_err=%.3e (half output)", maxErrH))

// Peak with loaded a,b
for (name, pipe, aBuf, bBuf, isH) in [("float", pPF, aB, bB, false), ("half", pPH, aH, bH, true)] {
  let threads = 65536
  let outb = dev.makeBuffer(length: threads*4, options: .storageModeShared)!
  func run(_ reps: Int) -> Double {
    let cb = q.makeCommandBuffer()!
    for _ in 0..<reps {
      let e = cb.makeComputeCommandEncoder()!
      e.setComputePipelineState(pipe); e.setBuffer(aBuf, offset:0, index:0); e.setBuffer(bBuf, offset:0, index:1); e.setBuffer(outb, offset:0, index:2)
      e.dispatchThreadgroups(MTLSize(width: threads/128, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:128, height:1, depth:1))
      e.endEncoding()
    }
    cb.commit(); cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
  }
  _ = run(2)
  var ts: [Double] = []
  let reps = 30
  for _ in 0..<5 { ts.append(run(reps)) }
  let secs = ts.sorted()[2]
  let simdgroups = Double(threads/32)
  let flops = simdgroups * 4.0 * 1024.0 * 1024.0 * Double(reps)
  print(String(format: "peak_loaded_%@ TFLOPS=%.2f", name, flops/secs/1e12))
}

// Determinism and row independence: compute row 0 of matmul varying other rows
func matmulRowBits(rowA: [Float], B: [Float]) -> [UInt32] {
  // full 8x8 result via simdgroup, return bits of row 0 (8 floats)
  var Afull = rowA + [Float](repeating: 0, count: 56)
  let ab = dev.makeBuffer(bytes: &Afull, length: 64*4, options: .storageModeShared)!
  let bb = dev.makeBuffer(bytes: B, length: 64*4, options: .storageModeShared)!
  let cb = dev.makeBuffer(length: 64*4, options: .storageModeShared)!
  let cbcmd = q.makeCommandBuffer()!
  let e = cbcmd.makeComputeCommandEncoder()!
  e.setComputePipelineState(pF); e.setBuffer(ab, offset:0, index:0); e.setBuffer(bb, offset:0, index:1); e.setBuffer(cb, offset:0, index:2)
  e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1))
  e.endEncoding(); cbcmd.commit(); cbcmd.waitUntilCompleted()
  let p = cb.contents().bindMemory(to: Float.self, capacity: 64)
  return (0..<8).map { p[$0].bitPattern }
}
let Bmat = randmat(64, seed: 7)
let base = randmat(64, seed: 8)
let r0 = Array(base[0..<8])
let bitsBase = matmulRowBits(rowA: r0, B: Bmat)
var rowIndependent = true, deterministic = true
for t in 0..<20 {
  var alt = r0 + randmat(56, seed: UInt64(100+t))
  let bits = matmulRowBits(rowA: alt, B: Bmat)
  if bits != bitsBase { rowIndependent = false }
  let bits2 = matmulRowBits(rowA: alt, B: Bmat)
  if bits2 != bits { deterministic = false }
}
print("simdgroup_float row_independent=\(rowIndependent) deterministic=\(deterministic) row0bits=\(bitsBase.map{String($0, radix:16)})")
