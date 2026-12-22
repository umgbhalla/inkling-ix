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
func fnv(_ bs: [MTLBuffer]) -> UInt64 {
  var h: UInt64 = 1469598103934665603
  for b in bs {
    let ptr = b.contents().bindMemory(to: UInt8.self, capacity: b.length)
    for i in 0..<b.length { h = (h ^ UInt64(ptr[i])) &* 1099511628211 }
  }
  return h
}
func bench(_ name: String, _ bufs: [MTLBuffer], _ args: UnsafeRawPointer, _ argLen: Int, _ grid: Int, _ reps: Int, _ oldP: MTLComputePipelineState, _ newP: MTLComputePipelineState, _ outs: [MTLBuffer]) {
  func hashAll(_ p: MTLComputePipelineState) -> UInt64 {
    for b in outs { memset(b.contents(), 0, b.length) }
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p)
    for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
    e.setBytes(args, length: argLen, index: bufs.count)
    e.dispatchThreads(MTLSize(width: grid, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return fnv(outs)
  }
  let h0 = hashAll(oldP), h1 = hashAll(newP)
  print("HASH \(name) \(h0 == h1) \(h0) \(h1)")
  func time(_ p: MTLComputePipelineState) -> Double {
    let cb = q.makeCommandBuffer()!; let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p)
    for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
    e.setBytes(args, length: argLen, index: bufs.count)
    for _ in 0..<reps {
      e.dispatchThreads(MTLSize(width: grid, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
      e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
  }
  _ = time(oldP); _ = time(newP)
  var a: [Double] = [], b: [Double] = []
  for _ in 0..<20 { a.append(time(oldP)); b.append(time(newP)); b.append(time(newP)); a.append(time(oldP)) }
  let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
  print(String(format: "%@_AB old_us=%.2f new_us=%.2f speedup=%.3fx", name, ma, mb, ma/mb))
}
func pipe(_ path: String, _ fn: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: fn)!)
}
let pOld = pipe(oldLibPath, "conv_static"), pNew = pipe(newLibPath, "conv_static")
let tokens = 4, stride = H
let x = makeFloat(tokens * stride, 0.04), hist = makeFloat(PAST * H, 0.02), w = makeHalf4(H), y = makeFloat(tokens * stride, 0)
struct ChunkArgs { var pos: UInt32; var stride: UInt32; var tokens: UInt32 }
var ca = ChunkArgs(pos: 9, stride: UInt32(stride), tokens: UInt32(tokens))
bench("CONV_STATIC", [x, hist, w, y], &ca, MemoryLayout.size(ofValue: ca), tokens * H, 80, pOld, pNew, [y])
let rOld = pipe(oldLibPath, "residual"), rNew = pipe(newLibPath, "residual")
let moe = makeFloat(tokens * stride, 0.03), P = makeFloat(tokens * stride, 0.02), A = makeFloat(tokens * stride, 0.01), next = makeFloat(tokens * stride, 0)
struct ResidualArgs { var pos: UInt32; var stride: UInt32; var tokens: UInt32; var boundary: UInt32 }
var ra = ResidualArgs(pos: 9, stride: UInt32(stride), tokens: UInt32(tokens), boundary: 0)
bench("RESIDUAL", [moe, hist, w, P, A, next], &ra, MemoryLayout.size(ofValue: ra), tokens * H, 80, rOld, rNew, [next])
