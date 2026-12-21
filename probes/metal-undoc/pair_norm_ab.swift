import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = sinf(Float(i) * 0.017) * scale }
  return b
}
func makeHalf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 9) * 13) & 0xffff) }
  return b
}
let x = makeFloat(H, 0.05), m = makeFloat(H, 0.04), y = makeFloat(2 * H, 0)
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "pair_norm")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func runHash(_ p: MTLComputePipelineState, reps: Int = 1) -> (Double, UInt64) {
  memset(y.contents(), 0, y.length)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  e.setBuffer(x, offset: 0, index: 0); e.setBuffer(m, offset: 0, index: 1); e.setBuffer(y, offset: 0, index: 2)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let ptr = y.contents().bindMemory(to: UInt8.self, capacity: 2 * H * 4)
  var acc: UInt64 = 1469598103934665603
  for i in 0..<(2 * H * 4) { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps), acc)
}
let h0 = runHash(pOld), h1 = runHash(pNew)
print("HASH_EQUAL \(h0.1 == h1.1) \(h0.1) \(h1.1)")
func bench(_ p: MTLComputePipelineState) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  e.setBuffer(x, offset: 0, index: 0); e.setBuffer(m, offset: 0, index: 1); e.setBuffer(y, offset: 0, index: 2)
  for _ in 0..<100 {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / 100.0
}
_ = bench(pOld); _ = bench(pNew)
var a: [Double] = [], b: [Double] = []
for _ in 0..<20 { a.append(bench(pOld)); b.append(bench(pNew)); b.append(bench(pNew)); a.append(bench(pOld)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "PAIR_NORM_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
