import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let n = Int(CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : "256") ?? 256
let pos = UInt32(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "1280") ?? 1280
let win = UInt32(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "1024") ?? 1024
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let cap = 1280, stride = 32768
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
func fillFloat(_ b: MTLBuffer, _ valid: Int, _ scale: Float) {
  let p = b.contents().bindMemory(to: Float.self, capacity: b.length / 4)
  for t in 0..<n { let base = t * stride; for i in 0..<valid { p[base + i] = Float((i * 37 + t * 11) % 1009) * 0.001 * scale } }
}
func makeFloat(_ valid: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * stride * 4, options: .storageModeShared)!
  fillFloat(b, valid, scale); return b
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
func run(_ p: MTLComputePipelineState, reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 8 * n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func hashOut(_ p: MTLComputePipelineState) -> UInt64 {
  memset(out.contents(), 0, out.length); _ = run(p, reps: 1)
  let ptr = out.contents().bindMemory(to: UInt8.self, capacity: out.length)
  var h: UInt64 = 1469598103934665603
  for i in 0..<out.length { h = (h ^ UInt64(ptr[i])) &* 1099511628211 }
  return h
}
let names = CommandLine.arguments.count > 5 ? Array(CommandLine.arguments[5...]) : ["attn_noexp", "attn_noscore", "attn_nosum", "attn_nov", "attn_nobias", "attn_sharedscore"]
let base = pipe("attn_base")
for nm in names { _ = run(pipe(nm), reps: 2) }
_ = run(base, reps: 2)
let baseHash = hashOut(base)
print(String(format: "BASE hash=%llu n=%d pos=%u win=%u", baseHash, n, pos, win))
for nm in names {
  let vp = pipe(nm)
  // interleaved ABBA, 3 rounds = 6 base + 6 variant timings
  var a: [Double] = [], b: [Double] = []
  for _ in 0..<3 { a.append(run(base, reps: 6)); b.append(run(vp, reps: 6)); b.append(run(vp, reps: 6)); a.append(run(base, reps: 6)) }
  let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
  let saved = ma - mb
  print(String(format: "%@ base_us=%.2f var_us=%.2f saved_us=%.2f saved_pct=%.2f hash=%llu same_out=%d", nm, ma, mb, saved, 100.0 * saved / ma, hashOut(vp), hashOut(vp) == baseHash ? 1 : 0))
}
