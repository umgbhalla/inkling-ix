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
let H = 2304, cap = 2048, pos = 153, first = 0
func buf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt8.self, capacity: n)
  for i in 0..<n { p[i] = UInt8((i * 37 + 11) & 0x3f) }  // finite small bf16-ish bytes
  return b
}
let sizes = [H*4, H*4, 4*H*4, 4*H*4, 8192*2, 8192*2, 32*4, 32*4, cap*1024*2, cap*1024*2,
             H*4, 384*4, H*2, 384*2, 16*1024*2, 24*4, 3072*4, 3072*4, H*4, 24*cap*4]
let bufs = sizes.map(buf)
// zero K/V and scale tables to safe small values
memset(bufs[8].contents(), 0, bufs[8].length); memset(bufs[9].contents(), 0, bufs[9].length)
for i in [12, 13, 14, 15, 16] { memset(bufs[i].contents(), 0, bufs[i].length) }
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
func run(_ p: MTLComputePipelineState, _ globalPos: UInt32 = 0, _ globalFirst: UInt32 = 0, _ dyn: UInt32 = 0) -> Double {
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
// correctness: copy outputs of old vs new by running each into separate out buffers is complex; compare
// hash of output buffers after old/new runs (reset inputs first).
func outputsHash(_ p: MTLComputePipelineState) -> [UInt64] {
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
var a: [Double] = [], b: [Double] = []
for _ in 0..<15 {
  a.append(run(pOld)); b.append(run(pNew))
  b.append(run(pNew)); a.append(run(pOld))
}
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "ATTN_ALL_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
