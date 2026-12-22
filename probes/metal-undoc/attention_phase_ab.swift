import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!
func pipe(_ p: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: p))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "attention_all")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
let q = dev.makeCommandQueue()!
let H = 2304, first = 0
let pos = Int(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "57") ?? 57
let cap = max(64, pos + 1)
let kvRows = 2048
func buf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt8.self, capacity: n)
  for i in 0..<n { p[i] = UInt8((i * 37 + 11) & 0x3f) }  // finite small bf16-ish bytes
  return b
}
let sizes = [H*4, H*4, 32*H*4, 32*H*4, 8192*2, 8192*2, 32*4, 32*4, kvRows*1024*2, kvRows*1024*2,
             H*4, 384*4, H*2, 384*2, 16*1024*2, 24*4, 3072*4, 3072*4, H*4, 24*cap*4]
let bufs = sizes.map(buf)
// zero all buffers, then fill the float inputs with sane values
for b in bufs { memset(b.contents(), 0, b.length) }
let kr = bufs[0].contents().bindMemory(to: Float.self, capacity: H)
let vr = bufs[1].contents().bindMemory(to: Float.self, capacity: H)
for i in 0..<H { kr[i] = Float((i % 7) - 3) * 0.01; vr[i] = Float((i % 5) - 2) * 0.01 }
// fill qraw/rel/proj with moderate values
let qp = bufs[10].contents().bindMemory(to: Float.self, capacity: H)
for i in 0..<H { qp[i] = Float((i % 7) - 3) * 0.1 }
let rp = bufs[11].contents().bindMemory(to: Float.self, capacity: 384)
for i in 0..<384 { rp[i] = Float((i % 5) - 2) * 0.1 }
let pp = bufs[14].contents().bindMemory(to: UInt16.self, capacity: 16*1024)
for i in 0..<(16*1024) { let f = Float((i % 5) - 2) * 0.1; pp[i] = UInt16((f.bitPattern >> 16) & 0xffff) }
let gp = bufs[16].contents().bindMemory(to: Float.self, capacity: 3072)
for i in 0..<3072 { gp[i] = 0.1 }
let sp = bufs[15].contents().bindMemory(to: Float.self, capacity: 24)
for i in 0..<24 { sp[i] = 0.2 }
var args = (UInt32(pos), UInt32(first), UInt32(cap), UInt32(0), Float(0))
func run(_ p: MTLComputePipelineState, _ globalPos: UInt32 = UInt32(pos), _ globalFirst: UInt32 = UInt32(first), _ dyn: UInt32 = 0) -> Double {
  var a = args
  a.0 = globalPos; a.1 = globalFirst; a.3 = dyn
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&a, length: MemoryLayout.size(ofValue: a), index: 20)
  e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6
}
func bench(_ p: MTLComputePipelineState, reps: Int = 20) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var a = args
  e.setBytes(&a, length: MemoryLayout.size(ofValue: a), index: 20)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { print("ERR", err) }
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
// correctness: copy outputs of old vs new by running each into separate out buffers is complex; compare
// hash of output buffers after old/new runs (reset inputs first).
func outputsHash(_ p: MTLComputePipelineState) -> [UInt64] {
  for idx in [17, 18, 19] { memset(bufs[idx].contents(), 0, bufs[idx].length) }
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 20)
  e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  var h = [UInt64](); var acc: UInt64 = 1469598103934665603
  for idx in [17, 18, 19] {
    let ptr = bufs[idx].contents().bindMemory(to: UInt8.self, capacity: bufs[idx].length)
    for i in 0..<bufs[idx].length { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
    h.append(acc)
  }
  return h
}
_ = run(pOld); _ = run(pNew)
let hOld = outputsHash(pOld), hNew = outputsHash(pNew)
print("HASH_EQUAL \(hOld == hNew) \(hOld) \(hNew)")
_ = bench(pOld); _ = bench(pNew)
var a: [Double] = [], b: [Double] = []
for _ in 0..<8 {
  a.append(bench(pOld)); b.append(bench(pNew))
  b.append(bench(pNew)); a.append(bench(pOld))
}
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print("POS", pos); print(String(format: "ATTN_ALL_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
