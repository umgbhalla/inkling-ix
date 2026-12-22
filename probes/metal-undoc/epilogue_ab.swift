import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304, PAST = 32
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = sinf(Float(i) * 0.017 + 0.3) * scale }
  return b
}
func makeHalf4(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 8, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n * 4)
  for i in 0..<(n * 4) { p[i] = UInt16((0x3c00 + (i % 9) * 11) & 0xffff) }
  return b
}
let rows = makeFloat(8 * H, 0.02), hist = makeFloat(PAST * H, 0.0), w = makeHalf4(H)
let P = makeFloat(H, 0.03), A = makeFloat(H, 0.02), next = makeFloat(H, 0), moe = makeFloat(H, 0), F = makeFloat(H, 0)
let bufs = [rows, hist, w, P, A, next, moe, F]
struct EndArgs { var pos: UInt32; var boundary: UInt32 }
var args = EndArgs(pos: 7, boundary: 0)
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "epilogue")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func hashAll(_ p: MTLComputePipelineState) -> UInt64 {
  for b in [next, moe, F, hist] { memset(b.contents(), 0, b.length) }
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  e.dispatchThreads(MTLSize(width: H, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  var h: UInt64 = 1469598103934665603
  for b in [next, moe, F, hist] {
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
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  for _ in 0..<reps {
    e.dispatchThreads(MTLSize(width: H, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
_ = bench(pOld, reps: 10); _ = bench(pNew, reps: 10)
var a: [Double] = [], b: [Double] = []
for _ in 0..<20 { a.append(bench(pOld)); b.append(bench(pNew)); b.append(bench(pNew)); a.append(bench(pOld)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "EPILOGUE_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
