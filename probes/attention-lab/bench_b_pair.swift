import Foundation
import Metal
setbuf(stdout, nil)
let lanePath = CommandLine.arguments[1], basePath = CommandLine.arguments[2]
let n = 256, pos: UInt32 = 1280, win: UInt32 = 1024, cap = 1280, stride = 32768
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let lb = try! dev.makeLibrary(URL: URL(fileURLWithPath: lanePath))
let bb = try! dev.makeLibrary(URL: URL(fileURLWithPath: basePath))
let fast = try! dev.makeComputePipelineState(function: lb.makeFunction(name: "attn_mma_q8_c8")!)
let base = try! dev.makeComputePipelineState(function: bb.makeFunction(name: "attention_chunk_compact")!)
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
_ = run(base, grid: 8 * n, threads: 256, reps: 2); _ = run(fast, grid: 768, threads: 256, reps: 2)
var a: [Double] = [], b: [Double] = []
for _ in 0..<4 { a.append(run(base, grid: 8 * n, threads: 256, reps: 6)); b.append(run(fast, grid: 768, threads: 256, reps: 6)); b.append(run(fast, grid: 768, threads: 256, reps: 6)); a.append(run(base, grid: 8 * n, threads: 256, reps: 6)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "PAIR baseline_us=%.2f mma_q8_c8_us=%.2f speedup=%.3fx", ma, mb, ma / mb))
