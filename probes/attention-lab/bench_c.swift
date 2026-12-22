import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let H = 2304, cols = 2 * H, rows = 64, wRows = 64
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ n: String) -> MTLComputePipelineState { try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!) }
let pPN = pipe("pair_norm_ref"), pG = pipe("gemv_ref"), pF = pipe("pair_down_fused")
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = Float((i * 37) % 1009) * 0.001 * scale }
  return b
}
func makeHalf4(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 8, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n * 4)
  for i in 0..<(n * 4) { p[i] = UInt16((0x3c00 + (i % 13) * 9) & 0xffff) }
  return b
}
let d = makeFloat(H, 0.03), m = makeFloat(H, 0.02), pair = makeFloat(2 * H, 0), ctl = makeFloat(rows, 0), ctlF = makeFloat(rows, 0)
let W = makeHalf4(wRows * cols / 4)
struct GArgs { var cols: UInt32; var round: UInt32 }
var ga = GArgs(cols: UInt32(cols), round: 1)
func hash(_ b: MTLBuffer) -> UInt64 {
  let ptr = b.contents().bindMemory(to: UInt8.self, capacity: b.length)
  var h: UInt64 = 1469598103934665603
  for i in 0..<b.length { h = (h ^ UInt64(ptr[i])) &* 1099511628211 }
  return h
}
func runSep(_ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  for _ in 0..<reps {
    e.setComputePipelineState(pPN); e.setBuffer(d, offset: 0, index: 0); e.setBuffer(m, offset: 0, index: 1); e.setBuffer(pair, offset: 0, index: 2)
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
    e.setComputePipelineState(pG); e.setBuffer(W, offset: 0, index: 0); e.setBuffer(pair, offset: 0, index: 1)
    e.setBuffer(ctl, offset: 0, index: 2); e.setBytes(&ga, length: MemoryLayout.size(ofValue: ga), index: 3)
    e.dispatchThreadgroups(MTLSize(width: rows / 2, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func runFused(_ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pF); e.setBuffer(d, offset: 0, index: 0); e.setBuffer(m, offset: 0, index: 1); e.setBuffer(W, offset: 0, index: 2); e.setBuffer(ctlF, offset: 0, index: 3); e.setBytes(&ga, length: MemoryLayout.size(ofValue: ga), index: 4)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
_ = runSep(4); _ = runFused(4)
memset(ctl.contents(), 0, ctl.length); memset(ctlF.contents(), 0, ctlF.length); _ = runSep(1); _ = runFused(1)
let h1 = hash(ctl), h2 = hash(ctlF)
print("HASH_CTL_EQUAL \(h1 == h2) \(h1) \(h2)")
var a: [Double] = [], b: [Double] = []
for _ in 0..<8 { a.append(runSep(20)); b.append(runFused(20)); b.append(runFused(20)); a.append(runSep(20)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "PAIR_DOWN separate_us=%.2f fused_us=%.2f saved_us=%.2f speedup=%.3fx", ma, mb, ma - mb, ma / mb))
