import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let posArg = Int(CommandLine.arguments.count > 3 ? CommandLine.arguments[3] : "1200") ?? 1200
let dynArg = UInt32(CommandLine.arguments.count > 4 ? CommandLine.arguments[4] : "0") ?? 0
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let H = 2304
let pos = UInt32(posArg), dyn = dynArg
let first: UInt32 = dyn != 0 ? 0 : UInt32(max(0, posArg + 1 - 1024))
let cap = max(64, posArg + 1)
let kvRows = 2048
func pipe(_ path: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: path))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "attention_all")!)
}
let pOld = pipe(oldLibPath), pNew = pipe(newLibPath)
func makeFloat(_ n: Int, _ scale: Float) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 4, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: Float.self, capacity: n)
  for i in 0..<n { p[i] = sinf(Float(i) * 0.013 + 0.4) * scale }
  return b
}
func makeHalf(_ n: Int) -> MTLBuffer {
  let b = dev.makeBuffer(length: n * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: n)
  for i in 0..<n { p[i] = UInt16((0x3c00 + (i % 17) * 7) & 0xffff) }
  return b
}
let sizes = [H*4, H*4, 32*H*4, 32*H*4, 8192*2, 8192*2, 32*4, 32*4, kvRows*1024*2, kvRows*1024*2,
             H*4, 384*4, H*2, 384*2, 16*1024*2, 24*4, 3072*4, 3072*4, H*4, 24*cap*4]
let bufs = sizes.map { _ in makeFloat(1, 0) } // placeholder
// allocate typed buffers directly
func buf(_ n: Int, _ fill: UInt8) -> MTLBuffer {
  let b = dev.makeBuffer(length: n, options: .storageModeShared)!
  memset(b.contents(), Int32(fill), n)
  return b
}
let real = sizes.enumerated().map { idx, n -> MTLBuffer in
  if idx == 8 || idx == 9 || idx == 0 || idx == 1 || idx == 4 || idx == 5 || idx == 6 || idx == 7 || (idx >= 10 && idx <= 18) {
    return buf(n, 0)
  }
  return buf(n, 0x20)
}
// fill sane values
let qraw = real[10].contents().bindMemory(to: Float.self, capacity: H)
let kraw = real[0].contents().bindMemory(to: Float.self, capacity: H)
let vraw = real[1].contents().bindMemory(to: Float.self, capacity: H)
for i in 0..<H { qraw[i] = Float((i % 7) - 3) * 0.01; kraw[i] = Float((i % 5) - 2) * 0.01; vraw[i] = Float((i % 9) - 4) * 0.01 }
let rel = real[11].contents().bindMemory(to: Float.self, capacity: 384)
for i in 0..<384 { rel[i] = Float((i % 5) - 2) * 0.02 }
let qscale = real[12].contents().bindMemory(to: UInt16.self, capacity: H)
let rscale = real[13].contents().bindMemory(to: UInt16.self, capacity: 384)
for i in 0..<H { qscale[i] = UInt16(0x3c00 + (i % 3) * 17) }
for i in 0..<384 { rscale[i] = UInt16(0x3c00 + (i % 3) * 17) }
let proj = real[14].contents().bindMemory(to: UInt16.self, capacity: 16*1024)
for i in 0..<(16*1024) { proj[i] = UInt16(0x3c00 + (i % 7) * 11) }
let sink = real[15].contents().bindMemory(to: Float.self, capacity: 24)
for i in 0..<24 { sink[i] = 0.02 }
let gate = real[16].contents().bindMemory(to: Float.self, capacity: 3072)
for i in 0..<3072 { gate[i] = 0.03 * Float((i % 5) + 1) }
let kw = real[4].contents().bindMemory(to: UInt16.self, capacity: 8192)
let vw = real[5].contents().bindMemory(to: UInt16.self, capacity: 8192)
for i in 0..<8192 { kw[i] = 0x3c00; vw[i] = 0x3c00 }
let K = real[8].contents().bindMemory(to: UInt16.self, capacity: kvRows*1024)
let V = real[9].contents().bindMemory(to: UInt16.self, capacity: kvRows*1024)
for i in 0..<(kvRows*1024) { K[i] = UInt16(0x3c00 + (i % 9) * 13); V[i] = UInt16(0x3c00 + (i % 11) * 7) }
let bufsF = real
var args = (pos, first, UInt32(cap), dyn, Float(0))
func dispatch(_ p: MTLComputePipelineState, _ e: MTLComputeCommandEncoder) {
  for (i, b) in bufsF.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 20)
  e.dispatchThreadgroups(MTLSize(width: 24, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
}
func run(_ p: MTLComputePipelineState, reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for _ in 0..<reps { dispatch(p, e); e.memoryBarrier(scope: .buffers) }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func hashOut(_ p: MTLComputePipelineState) -> UInt64 {
  memset(real[17].contents(), 0, real[17].length)
  for idx in [2, 3, 8, 9, 18, 19] { memset(real[idx].contents(), 0, real[idx].length) }
  // refresh deterministic input buffers for K/V/hist/score/qout
  let kh = real[2].contents().bindMemory(to: Float.self, capacity: 4*H); let vh = real[3].contents().bindMemory(to: Float.self, capacity: 4*H)
  for i in 0..<(4*H) { kh[i] = sinf(Float(i)*0.011+0.2)*0.02; vh[i] = sinf(Float(i)*0.007+0.1)*0.02 }
  let kr = real[8].contents().bindMemory(to: UInt16.self, capacity: kvRows*1024); let vr = real[9].contents().bindMemory(to: UInt16.self, capacity: kvRows*1024)
  for i in 0..<(kvRows*1024) { kr[i] = UInt16(0x3c00 + (i % 9) * 13); vr[i] = UInt16(0x3c00 + (i % 11) * 7) }
  let sc = real[19].contents().bindMemory(to: Float.self, capacity: 24*cap)
  for i in 0..<(24*cap) { sc[i] = 0 }
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  dispatch(p, e)
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  let ptr = real[17].contents().bindMemory(to: UInt8.self, capacity: real[17].length)
  var acc: UInt64 = 1469598103934665603
  for i in 0..<real[17].length { acc = (acc ^ UInt64(ptr[i])) &* 1099511628211 }
  return acc
}
let h0 = hashOut(pOld), h1 = hashOut(pNew)
print("HASH_OUT_EQUAL", h0 == h1, h0, h1, "pos", pos, "dyn", dyn, "first", first)
_ = run(pOld, reps: 3); _ = run(pNew, reps: 3)
var a: [Double] = [], b: [Double] = []
for _ in 0..<8 { a.append(run(pOld, reps: 10)); b.append(run(pNew, reps: 10)); b.append(run(pNew, reps: 10)); a.append(run(pOld, reps: 10)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "ATTN_LONG_AB old_us=%.2f new_us=%.2f speedup=%.3fx", ma, mb, ma/mb))
