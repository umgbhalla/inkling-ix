import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304
struct ResArgs { var nsrc: UInt32; var nq: UInt32; var add: Int32; var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32) }
print("ARG_SIZE", MemoryLayout<ResArgs>.size)
func makeBuf(_ n: Int, fill: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n / 4)
  for i in 0..<(n / 4) {
    let v = sinf(Float(i) * 0.001) * 0.02 + fill
    p[i] = v
  }
  return b
}
func makeUBuf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 7) * 17) & 0xffff) }
  return b
}
let R = makeBuf(16 * H * 4, fill: 0.0001)
let Q = makeBuf(3 * H * 4, fill: 0.0002)
let w = makeUBuf(H)
let out = makeBuf(3 * H * 4, fill: 0.0)
func pipe(_ path: String, _ name: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}
func runRes(_ p: MTLComputePipelineState, _ args: ResArgs, reps: Int = 1) -> (Double, UInt64) {
  let bufs = [R, Q, out]
  let zero = Data(repeating: 0, count: 3 * H * 4)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var a = args
  e.setBytes(&a, length: MemoryLayout<ResArgs>.size, index: 3)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { print("ERR", err) }
  let ptr = out.contents().bindMemory(to: UInt8.self, capacity: 3 * H * 4)
  var acc: UInt64 = 1469598103934665603
  for i in 0..<(3 * H * 4) { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3 / Double(reps)
  _ = zero
  return (ms, acc)
}
func runNorm(_ p: MTLComputePipelineState, _ args: ResArgs, reps: Int = 1) -> (Double, UInt64) {
  let bufs = [R, Q, w, out]
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  var a = args
  e.setBytes(&a, length: MemoryLayout<ResArgs>.size, index: 4)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 768, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error { print("ERR", err) }
  let ptr = out.contents().bindMemory(to: UInt8.self, capacity: 3 * H * 4)
  var acc: UInt64 = 1469598103934665603
  for i in 0..<(3 * H * 4) { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3 / Double(reps)
  return (ms, acc)
}
let pOldRes = pipe(oldLibPath, "attn_res"), pNewRes = pipe(newLibPath, "attn_res")
let pOldNorm = pipe(oldLibPath, "attn_res_norm"), pNewNorm = pipe(newLibPath, "attn_res_norm")
for (name, nq) in [("res2", UInt32(2)), ("res3", UInt32(3))] {
  let args = ResArgs(nsrc: 5, nq: nq, add: 4, src: (0, 1, 2, 3, 4, 0))
  _ = runRes(pOldRes, args, reps: 10); let ho = runRes(pOldRes, args, reps: 10)
  _ = runRes(pNewRes, args, reps: 10); let hn = runRes(pNewRes, args, reps: 10)
  print("HASH", name, ho.1 == hn.1, "old_ms", String(format: "%.4f", ho.0), "new_ms", String(format: "%.4f", hn.0))
  var a: [Double] = [], b: [Double] = []
  for _ in 0..<20 { a.append(runRes(pOldRes, args, reps: 50).0); b.append(runRes(pNewRes, args, reps: 50).0); b.append(runRes(pNewRes, args, reps: 50).0); a.append(runRes(pOldRes, args, reps: 50).0) }
  let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
  print(String(format: "ATTN_RES_%@ old_us=%.2f new_us=%.2f speedup=%.3fx", name, ma*1000, mb*1000, ma/mb))
}
do {
  let args = ResArgs(nsrc: 5, nq: 1, add: 4, src: (0, 1, 2, 3, 4, 0))
  _ = runNorm(pOldNorm, args, reps: 10); let ho = runNorm(pOldNorm, args, reps: 10)
  _ = runNorm(pNewNorm, args, reps: 10); let hn = runNorm(pNewNorm, args, reps: 10)
  print("HASH norm", ho.1 == hn.1, "old_ms", String(format: "%.4f", ho.0), "new_ms", String(format: "%.4f", hn.0))
  var a: [Double] = [], b: [Double] = []
  for _ in 0..<20 { a.append(runNorm(pOldNorm, args, reps: 50).0); b.append(runNorm(pNewNorm, args, reps: 50).0); b.append(runNorm(pNewNorm, args, reps: 50).0); a.append(runNorm(pOldNorm, args, reps: 50).0) }
  let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
  print(String(format: "ATTN_RES_NORM old_us=%.2f new_us=%.2f speedup=%.3fx", ma*1000, mb*1000, ma/mb))
}
