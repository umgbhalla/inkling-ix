// Settles two contradictions: (1) is there an MSL bf16 type on M4 (scalar `bfloat`, `simdgroup_bfloat8x8`)?
// (2) does fp32 arithmetic preserve or flush denormals, per math mode?
import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
func compile(_ src: String, _ mode: MTLMathMode, _ v: MTLLanguageVersion) -> MTLLibrary? {
  let o = MTLCompileOptions(); o.languageVersion = v; o.mathMode = mode
  do { return try dev.makeLibrary(source: src, options: o) } catch { print("  compile error: \(String(describing: error).split(separator: "\n").first ?? "")"); return nil }
}
func run(_ lib: MTLLibrary, _ name: String, _ inp: [UInt32], outCount: Int) -> [UInt32] {
  let p = try! dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
  let a = dev.makeBuffer(bytes: inp, length: inp.count*4, options: .storageModeShared)!
  let o = dev.makeBuffer(length: outCount*4, options: .storageModeShared)!
  let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p); e.setBuffer(a, offset: 0, index: 0); e.setBuffer(o, offset: 0, index: 1)
  e.dispatchThreads(MTLSize(width: 32, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let ptr = o.contents().bindMemory(to: UInt32.self, capacity: outCount)
  return Array(UnsafeBufferPointer(start: ptr, count: outCount))
}
func hex(_ x: UInt32) -> String { String(format: "0x%08x", x) }

print("== bf16 scalar type 'bfloat' ==")
let bsrc = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* x [[buffer(0)]], device uint* out [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  bfloat b = bfloat(x[g]);
  out[g] = as_type<uint>(float(b));
}
"""
// RNE reference for float->bf16
func bfRNE(_ f: UInt32) -> UInt32 { let lsb = (f >> 16) & 1; return ((f &+ 0x7FFF &+ lsb) & 0xFFFF0000) }
var bin: [UInt32] = []
for i in 0..<32 { bin.append(0x3F800000 &+ UInt32(i) &* 0x00004000 &+ (i % 2 == 0 ? 0x8000 : 0x7FFF)) } // ties and near-ties
for (vn, v) in [("3.1", MTLLanguageVersion.version3_1), ("3.2", .version3_2), ("4.0", .version4_0)] {
  if let lib = compile(bsrc, .safe, v) {
    let r = run(lib, "k", bin, outCount: 32)
    var rne = 0, trunc = 0
    for i in 0..<32 { if r[i] == bfRNE(bin[i]) { rne += 1 }; if r[i] == (bin[i] & 0xFFFF0000) { trunc += 1 } }
    print("  MSL \(vn): bfloat compiles+runs; float->bfloat matches RNE \(rne)/32, truncation \(trunc)/32")
  } else { print("  MSL \(vn): bfloat does NOT compile") }
}

print("== simdgroup_bfloat8x8 ==")
let ssrc = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* x [[buffer(0)]], device uint* out [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  threadgroup bfloat A[64]; threadgroup float C[64];
  for (uint i = g; i < 64; i += 32) A[i] = bfloat(x[i % 32]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  simdgroup_bfloat8x8 a; simdgroup_load(a, A, 8);
  simdgroup_float8x8 c = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  simdgroup_multiply_accumulate(c, a, a, c);
  simdgroup_store(c, C, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[g] = as_type<uint>(C[g]);
}
"""
for (vn, v) in [("3.1", MTLLanguageVersion.version3_1), ("4.0", .version4_0)] {
  if let lib = compile(ssrc, .safe, v) { let r = run(lib, "k", bin, outCount: 32); print("  MSL \(vn): simdgroup_bfloat8x8 compiles+runs; out[0]=\(hex(r[0]))") }
  else { print("  MSL \(vn): simdgroup_bfloat8x8 does NOT compile") }
}

print("== fp32 denormals ==")
let dsrc = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const float* x [[buffer(0)]], device uint* out [[buffer(1)]], uint g [[thread_position_in_grid]]) {
  float a = x[0], b = x[1], one = x[2], small = x[3];
  out[0] = as_type<uint>(a * one);      // denormal input * 1
  out[1] = as_type<uint>(a + b);        // denormal + denormal
  out[2] = as_type<uint>(small * small);// normal*normal -> denormal result
  out[3] = as_type<uint>(fma(small, small, a)); // fma producing denormal
  out[4] = as_type<uint>(a * 2.0f + 0.0f);
  out[5] = as_type<uint>(half(a) == half(0.0h) ? 1u : 0u);
}
"""
func fbits(_ f: Float) -> UInt32 { f.bitPattern }
let dinp: [UInt32] = [0x00000001, 0x00400000, fbits(1.0), fbits(1e-20)]
let cpu: [UInt32] = [0x00000001, 0x00400001, fbits(Float(1e-20) * Float(1e-20)), fbits(fmaf(1e-20, 1e-20, Float(bitPattern: 1))), 0x00000002]
for (mn, m) in [("safe", MTLMathMode.safe), ("relaxed", .relaxed), ("fast", .fast)] {
  if let lib = compile(dsrc, m, .version4_0) {
    let r = run(lib, "k", dinp, outCount: 6)
    let names = ["den*1", "den+den", "small*small", "fma->den", "den*2"]
    var s = "  mathMode=\(mn):"
    for i in 0..<5 { s += " \(names[i])=\(hex(r[i]))\(r[i] == cpu[i] ? "(=cpu)" : (r[i] & 0x7FFFFFFF == 0 ? "(FLUSHED)" : "(differs)"))" }
    print(s)
  }
}
print("cpu reference: " + cpu.map(hex).joined(separator: " "))
