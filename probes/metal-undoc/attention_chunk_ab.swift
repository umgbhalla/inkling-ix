import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let posArg = Int(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "900") ?? 900
let winArg = UInt32(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "1024") ?? 1024
let n = Int(CommandLine.arguments.count > 5 ? CommandLine.arguments[5] : "8") ?? 8
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let cap = 1280, stride = 32768
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "attention_chunk")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = sinf(Float(i) * 0.017 + 0.3) * scale }
  return b
}
func makeHalf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 13) * 9) & 0xffff) }
  return b
}
let qb = makeFloat(n * stride, 0.02), kb = makeHalf(cap * 1024), vb = makeHalf(cap * 1024)
let bias = makeFloat(n * stride, 0.01), sink = makeFloat(n * stride, 0.02), gate = makeFloat(n * stride, 0.03)
let score = makeFloat(n * stride, 0), out = makeFloat(n * stride, 0)
let bufs = [qb, kb, vb, bias, sink, gate, score, out]
var args = (UInt32(posArg), UInt32(stride), UInt32(cap), winArg)
func run(_ p: MTLComputePipelineState, reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 24 * n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func hashBuf(_ p: MTLComputePipelineState, _ bs: [MTLBuffer]) -> UInt64 {
  for b in bs { memset(b.contents(), 0, b.length) }
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  e.dispatchThreadgroups(MTLSize(width: 24 * n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  var acc: UInt64 = 1469598103934665603
  for b in bs {
    let ptr = b.contents().bindMemory(to: UInt8.self, capacity: b.length)
    for i in 0..<b.length { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  }
  return acc
}
let h0 = hashBuf(pOld, [out]), h1 = hashBuf(pNew, [out])
let s0 = hashBuf(pOld, [score]), s1 = hashBuf(pNew, [score])
print("HASH_OUT_EQUAL \(h0 == h1) \(h0) \(h1) HASH_SCORE_EQUAL \(s0 == s1) pos \(posArg) win \(winArg) n \(n)")
_ = run(pOld, reps: 3); _ = run(pNew, reps: 3)
var a: [Double] = [], b: [Double] = []
for _ in 0..<8 { a.append(run(pOld, reps: 10)); b.append(run(pNew, reps: 10)); b.append(run(pNew, reps: 10)); a.append(run(pOld, reps: 10)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "ATTN_CHUNK_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
