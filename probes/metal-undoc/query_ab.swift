import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let posArg = Int(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "384") ?? 384
let tauArg = Float(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "0") ?? 0
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = sinf(Float(i) * 0.013 + 0.2) * scale }
  return b
}
func makeHalf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 11) * 13) & 0xffff) }
  return b
}
let qraw = makeFloat(H, 0.02), rel = makeFloat(384, 0.02)
let qscale = makeHalf(H), rscale = makeHalf(384), proj = makeHalf(16 * 1024)
let qout = makeFloat(H, 0), bias = makeFloat(24 * 1024, 0)
let bufs = [qraw, rel, qscale, rscale, proj, qout, bias]
struct QueryArgs { var tau: Float; var pos: UInt32 }
var args = QueryArgs(tau: tauArg, pos: UInt32(posArg))
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "query")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func hashAll(_ p: MTLComputePipelineState) -> UInt64 {
  memset(qout.contents(), 0, qout.length); memset(bias.contents(), 0, bias.length)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 7)
  e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  var h: UInt64 = 1469598103934665603
  for b in [qout, bias] {
    let ptr = b.contents().bindMemory(to: UInt8.self, capacity: b.length)
    for i in 0..<b.length { h = (h ^ UInt64(ptr[i])) &* 1099511628211 }
  }
  return h
}
let h0 = hashAll(pOld), h1 = hashAll(pNew)
print("HASH_ALL_EQUAL \(h0 == h1) \(h0) \(h1)")
func bench(_ p: MTLComputePipelineState, reps: Int = 100) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 7)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
_ = bench(pOld, reps: 10); _ = bench(pNew, reps: 10)
var a: [Double] = [], b: [Double] = []
for _ in 0..<10 { a.append(bench(pOld)); b.append(bench(pNew)); b.append(bench(pNew)); a.append(bench(pOld)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "QUERY_AB old_us=%.2f new_us=%.2f speedup=%.3fx pos=%d tau=%.1f", ma, mb, ma/mb, posArg, tauArg))
