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
  for i in 0..<n { p[i] = sinf(Float(i) * 0.013) * scale }
  return b
}
func makeHalf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 11) * 13) & 0xffff) }
  return b
}
let d = makeFloat(H, 0.05), m = makeFloat(H, 0.04), out = makeFloat(H, 0)
let h = makeFloat(64, 0.03), gain = makeHalf(H * 64), forget = makeHalf(H * 64)
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "controller_up")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func run(_ p: MTLComputePipelineState, reps: Int) -> (Double, UInt64) {
  memset(out.contents(), 0, out.length)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  let bufs = [d, m, h, gain, forget, out]
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  for _ in 0..<reps {
    e.dispatchThreads(MTLSize(width: H, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let ptr = out.contents().bindMemory(to: UInt8.self, capacity: H * 4)
  var acc: UInt64 = 1469598103934665603
  for i in 0..<(H * 4) { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  return ((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps), acc)
}
let h0 = run(pOld, reps: 1), h1 = run(pNew, reps: 1)
print("HASH_EQUAL \(h0.1 == h1.1) \(h0.1) \(h1.1)")
func bench(_ p: MTLComputePipelineState) -> Double { run(p, reps: 100).0 }
_ = bench(pOld); _ = bench(pNew)
var a: [Double] = [], b: [Double] = []
for _ in 0..<20 { a.append(bench(pOld)); b.append(bench(pNew)); b.append(bench(pNew)); a.append(bench(pOld)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "CONTROLLER_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
