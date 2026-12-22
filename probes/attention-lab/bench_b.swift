import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let n = 256, pos: UInt32 = 1280, win: UInt32 = 1024, cap = 1280, stride = 32768
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func makeFloat(_ valid: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * stride * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n * stride)
  for t in 0..<n { let base = t * stride; for i in 0..<valid { p[base + i] = Float((i * 37 + t * 11) % 1009) * 0.001 * scale } }
  return b
}
func makeHalf(_ cnt: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: cnt * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: cnt)
  for i in 0..<cnt { p[i] = UInt16((0x3c00 + (i % 13) * 9) & 0xffff) }
  return b
}
let qb = makeFloat(24 * 128, 0.02), kb = makeHalf(cap * 1024), vb = makeHalf(cap * 1024)
let bias = makeFloat(24 * 1024, 0.01), sink = makeFloat(24, 0.02), gate = makeFloat(24 * 128, 0.03)
let score = makeFloat(0, 0), out = makeFloat(0, 0)
let bufs = [qb, kb, vb, bias, sink, gate, score, out]
var args = (pos, UInt32(stride), UInt32(cap), win)
func run(_ p: MTLComputePipelineState, grid: Int, threads: Int, reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: grid, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
// baseline attention_chunk_compact from the same library (we compile it in too)
for Q in [8, 16, 32] {
  let grid = 6144 / Q
  for C in [1, 2, 4, 8] {
    let nm = "attn_mma_q\(Q)_c\(C)"
    let p = pipe(nm)
    var best = Double.infinity
    for _ in 0..<3 {
      let t = run(p, grid: grid, threads: 32 * C, reps: 4)
      best = min(best, t)
    }
    print(String(format: "%@ grid=%d threads=%d us=%.2f", nm, grid, 32 * C, best))
  }
}
