import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
let pKV = pipe("kv_store"), pQuery = pipe("query"), pB2 = pipe("attention_b2")
let pA2 = pipe("attention_all_v2"), pA1 = pipe("attention_all")
let H = 2304, PAST = 32, RING = 1280, maxCap = 1600
struct KVArgs { var pos: UInt32; var dynamic: UInt32; var stride: UInt32 }
struct QueryArgs { var tau: Float; var pos: UInt32 }
struct B2Args { var pos: UInt32; var stride: UInt32; var cap: UInt32; var window: UInt32; var tokens: UInt32 }
struct AArgs { var pos: UInt32; var first: UInt32; var cap: UInt32; var dynamic: UInt32; var tau: Float }
func makeFloat(_ n: Int, _ seed: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = Float(((i * 37 + seed * 11) % 1009) - 504) / 504.0 * scale }
  return b
}
func makeU16(_ n: Int, _ seed: Int, _ base: Int, _ span: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16(base + ((i * 17 + seed * 13) % span)) }
  return b
}
func makeZero(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  memset(b.contents(), 0, n * 4); return b
}
let kraw = makeFloat(1024, 1, 0.04), vraw = makeFloat(1024, 2, 0.04)
let khist = makeFloat(PAST * H, 3, 0.02), vhist = makeFloat(PAST * H, 4, 0.02)
let kw = makeU16(4096, 5, 0x3c00, 0x180), vw = makeU16(4096, 6, 0x3c00, 0x180)
let ktap = makeFloat(32, 7, 0.02), vtap = makeFloat(32, 8, 0.02)
let qraw = makeFloat(3072, 9, 0.05), rel = makeFloat(384, 10, 0.03)
let qscale = makeU16(3072, 11, 0x3c00, 0x180), rscale = makeU16(384, 12, 0x3c00, 0x180)
let proj = makeU16(16 * 1024, 13, 0x3c00, 0x180)
let sink = makeFloat(24, 14, 0.5), gate = makeFloat(3072, 15, 0.4)
let qb = makeFloat(3072, 16, 0), bias = makeFloat(24 * 1024, 17, 0), score = makeFloat(24 * maxCap, 18, 0)
let outA = makeZero(3072), outB = makeZero(3072)
let rows = maxCap
let baseK = dev.makeBuffer(length: rows * 1024 * 2, options: .storageModeShared)!
let baseV = dev.makeBuffer(length: rows * 1024 * 2, options: .storageModeShared)!
let K = dev.makeBuffer(length: rows * 1024 * 2, options: .storageModeShared)!
let V = dev.makeBuffer(length: rows * 1024 * 2, options: .storageModeShared)!
do {
  let kp = baseK.contents().bindMemory(to: UInt16.self, capacity: rows * 1024)
  let vp = baseV.contents().bindMemory(to: UInt16.self, capacity: rows * 1024)
  for i in 0..<(rows * 1024) {
    kp[i] = UInt16(0x3c00 + ((i * 19) % 0x200))
    vp[i] = UInt16(0x3c00 + ((i * 23) % 0x200))
  }
}
func resetKVCache(_ cap: Int) {
  let rounded = (cap + 7) / 8 * 8
  let kp = K.contents().bindMemory(to: UInt16.self, capacity: rows * 1024)
  let vp = V.contents().bindMemory(to: UInt16.self, capacity: rows * 1024)
  memcpy(K.contents(), baseK.contents(), cap * 2048)
  memcpy(V.contents(), baseV.contents(), cap * 2048)
  if rounded > cap { memset(kp + cap * 1024, 0, (rounded - cap) * 2048); memset(vp + cap * 1024, 0, (rounded - cap) * 2048) }
}
func testCase(pos: UInt32, cap: Int, global: Bool) -> Bool {
  let dyn: UInt32 = global ? 1 : 0, window: UInt32 = global ? 0 : 1024
  let tau: Float = global ? 1.0 : 0.0
  let first: UInt32 = global ? 0 : (pos + 1 > 1024 ? pos + 1 - 1024 : 0)
  resetKVCache(cap)
  memset(qb.contents(), 0, 3072 * 4); memset(bias.contents(), 0, 24 * 1024 * 4)
  memset(score.contents(), 0, 24 * maxCap * 4); memset(outA.contents(), 0, 3072 * 4); memset(outB.contents(), 0, 3072 * 4)
  let capU = UInt32(cap)
  // reference: kv_store -> query -> attention_b2
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pKV)
  let kvBufs = [kraw, vraw, khist, vhist, kw, vw, ktap, vtap, K, V]
  for (i, b) in kvBufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var kva = KVArgs(pos: pos, dynamic: dyn, stride: 0)
  e.setBytes(&kva, length: MemoryLayout.size(ofValue: kva), index: 10)
  e.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  e.setComputePipelineState(pQuery)
  let qBufs = [qraw, rel, qscale, rscale, proj, qb, bias]
  for (i, b) in qBufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var qa = QueryArgs(tau: tau, pos: pos)
  e.setBytes(&qa, length: MemoryLayout.size(ofValue: qa), index: 7)
  e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  e.setComputePipelineState(pB2)
  let b2Bufs = [qb, K, V, bias, sink, gate, score, outB]
  for (i, b) in b2Bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var b2a = B2Args(pos: pos, stride: 40960, cap: capU, window: window, tokens: 1)
  e.setBytes(&b2a, length: MemoryLayout.size(ofValue: b2a), index: 8)
  e.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  // new: attention_all_v2
  resetKVCache(cap)
  memset(qb.contents(), 0, 3072 * 4); memset(bias.contents(), 0, 24 * 1024 * 4)
  memset(score.contents(), 0, 24 * maxCap * 4); memset(outA.contents(), 0, 3072 * 4)
  let cb2 = q.makeCommandBuffer()!, e2 = cb2.makeComputeCommandEncoder()!
  e2.setComputePipelineState(pA2)
  let aBufs = [kraw, vraw, khist, vhist, kw, vw, ktap, vtap, K, V, qraw, rel, qscale, rscale, proj, sink, gate, outA, qb, score]
  for (i, b) in aBufs.enumerated() { e2.setBuffer(b, offset: 0, index: i) }
  var aa = AArgs(pos: pos, first: first, cap: capU, dynamic: dyn, tau: tau)
  e2.setBytes(&aa, length: MemoryLayout.size(ofValue: aa), index: 20)
  e2.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e2.endEncoding(); cb2.commit(); cb2.waitUntilCompleted()
  let a = outA.contents().bindMemory(to: UInt32.self, capacity: 3072)
  let b = outB.contents().bindMemory(to: UInt32.self, capacity: 3072)
  var diffs = 0, firstDesc = ""
  for i in 0..<3072 where a[i] != b[i] {
    diffs += 1
    if firstDesc.isEmpty { firstDesc = String(format: "head=%d dim=%d new=%08x b2=%08x", i / 128, i % 128, a[i], b[i]) }
  }
  let label = global ? "global" : "local"
  print("\(label) pos=\(pos) cap=\(cap) diffs=\(diffs) \(firstDesc)")
  return diffs == 0
}
var allOK = true
for cap in [1600, 1359, 1361] {
  for global in [false, true] {
    for pos: UInt32 in [0, 7, 255, 1023, 1024, 1270, 1280] {
      allOK = testCase(pos: pos, cap: cap, global: global) && allOK
    }
  }
}
// near-cap tail cases for rounded row storage (#663)
allOK = testCase(pos: 1358, cap: 1359, global: true) && allOK
allOK = testCase(pos: 1360, cap: 1361, global: true) && allOK
allOK = testCase(pos: 1358, cap: 1359, global: false) && allOK
allOK = testCase(pos: 1360, cap: 1361, global: false) && allOK
print("B4_BYTES_ALL_EQUAL \(allOK ? 1 : 0)")
// paired timing vs attention_all at local pos 32/255/1280
func runKernel(_ p: MTLComputePipelineState, _ bufs: [MTLBuffer], _ args: UnsafeRawPointer, _ argLen: Int, _ argIndex: Int, _ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(args, length: argLen, index: argIndex)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
let capT = 1600
resetKVCache(capT)
for pos: UInt32 in [32, 255, 1280] {
  let first: UInt32 = pos + 1 > 1024 ? pos + 1 - 1024 : 0
  var aa1 = AArgs(pos: pos, first: first, cap: UInt32(capT), dynamic: 0, tau: 0)
  var aa2 = aa1
  let bufs1 = [kraw, vraw, khist, vhist, kw, vw, ktap, vtap, K, V, qraw, rel, qscale, rscale, proj, sink, gate, outA, qb, score]
  _ = runKernel(pA2, bufs1, &aa1, MemoryLayout.size(ofValue: aa1), 20, 3)
  _ = runKernel(pA1, bufs1, &aa1, MemoryLayout.size(ofValue: aa1), 20, 3)
  var a: [Double] = [], b: [Double] = []
  for _ in 0..<4 {
    a.append(runKernel(pA1, bufs1, &aa1, MemoryLayout.size(ofValue: aa1), 20, 10))
    b.append(runKernel(pA2, bufs1, &aa2, MemoryLayout.size(ofValue: aa2), 20, 10))
    b.append(runKernel(pA2, bufs1, &aa2, MemoryLayout.size(ofValue: aa2), 20, 10))
    a.append(runKernel(pA1, bufs1, &aa1, MemoryLayout.size(ofValue: aa1), 20, 10))
  }
  let ma = a.sorted()[a.count / 2], mb = b.sorted()[b.count / 2]
  print(String(format: "TIME local pos=%u attention_all=%.2f a2=%.2f speedup=%.3fx (a2 %.2f%% vs all)", pos, ma, mb, ma / mb, 100 * (mb - ma) / ma))
}
