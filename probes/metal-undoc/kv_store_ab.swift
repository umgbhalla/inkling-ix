import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dynArg = UInt32(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "0") ?? 0
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304, n = 64, stride = 4096, rows = 2048
func makeFloat(_ count: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: count * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: count)
  for i in 0..<count { p[i] = sinf(Float(i) * 0.011 + 0.2) * scale }
  return b
}
func makeHalf(_ count: Int, _ odd: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: count * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: count)
  for i in 0..<count { p[i] = UInt16((0x3c00 + (i % (7 + odd)) * 11) & 0xffff) }
  return b
}
let kraw = makeFloat(n * stride, 0.01), vraw = makeFloat(n * stride, 0.01)
let khist = makeFloat(32 * H, 0.01), vhist = makeFloat(32 * H, 0.01)
let kw = makeHalf(4096, 0), vw = makeHalf(4096, 1)
let ktap = makeFloat(n * stride, 0.005), vtap = makeFloat(n * stride, 0.006)
func makeKV() -> MTLBuffer {
  let b = dev.makeBuffer(length: rows * 1024 * 2, options: .storageModeShared)!
  memset(b.contents(), 0, b.length)
  return b
}
let K = makeKV(), V = makeKV()
struct KVArgs { var pos: UInt32; var dynamic: UInt32; var stride: UInt32 }
var args = KVArgs(pos: 32, dynamic: dynArg, stride: UInt32(stride))
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "kv_store")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
let bufs = [kraw, vraw, khist, vhist, kw, vw, ktap, vtap, K, V] as [MTLBuffer]
func encode(_ p: MTLComputePipelineState, _ e: MTLComputeCommandEncoder) {
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 10)
  e.dispatchThreadgroups(MTLSize(width: 8 * n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
}
func hashKV(_ p: MTLComputePipelineState) -> UInt64 {
  memset(K.contents(), 0, K.length); memset(V.contents(), 0, V.length)
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  encode(p, e)
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  var h: UInt64 = 1469598103934665603
  for b in [K, V] {
    let ptr = b.contents().bindMemory(to: UInt8.self, capacity: b.length)
    for i in 0..<b.length { h = (h ^ UInt64(ptr[i])) &* 1099511628211 }
  }
  return h
}
let h0 = hashKV(pOld), h1 = hashKV(pNew)
print("HASH_KV_EQUAL \(h0 == h1) \(h0) \(h1) dyn \(dynArg)")
func bench(_ p: MTLComputePipelineState, reps: Int = 30) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 10)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 8 * n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
_ = bench(pOld, reps: 5); _ = bench(pNew, reps: 5)
var a: [Double] = [], b: [Double] = []
for _ in 0..<10 { a.append(bench(pOld)); b.append(bench(pNew)); b.append(bench(pNew)); a.append(bench(pOld)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "KV_STORE_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
