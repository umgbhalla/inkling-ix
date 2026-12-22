import Foundation
import Metal
setbuf(stdout, nil)
let b2LibPath = CommandLine.arguments[1], baseLibPath = CommandLine.arguments[2], realPath = CommandLine.arguments[3]
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let b2lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: b2LibPath))
let baselib = try! dev.makeLibrary(URL: URL(fileURLWithPath: baseLibPath))
let pB2 = try! dev.makeComputePipelineState(function: b2lib.makeFunction(name: "attention_b2")!)
let pBaseCompact = try! dev.makeComputePipelineState(function: baselib.makeFunction(name: "attention_chunk_compact")!)
let pBase24 = try! dev.makeComputePipelineState(function: baselib.makeFunction(name: "attention_chunk")!)
let cap = 1600, stride = 40960, capRows = 1600, T = 26
let raw = try! Data(contentsOf: URL(fileURLWithPath: realPath))
let qCount = T * 3072, kvCount = T * 1024
let totalFloats = (raw.count - (2 * kvCount * 2)) / 4
let realQ: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(qCount)) }
let kOff = qCount * 4
let realK: [UInt16] = raw[kOff..<(kOff + kvCount * 2)].withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
let vOff = kOff + kvCount * 2
let realV: [UInt16] = raw[vOff..<(vOff + kvCount * 2)].withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
func makeHalves() -> MTLBuffer {
  let b = dev.makeBuffer(length: capRows * 1024 * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: capRows * 1024)
  for row in 0..<capRows {
    let src = (row % T) * 1024
    let dst = row * 1024
    for i in 0..<1024 { p[dst + i] = realK[src + i] }
  }
  return b
}
func makeHalfBuf(_ src: [UInt16]) -> MTLBuffer {
  let b = dev.makeBuffer(length: capRows * 1024 * 2, options: .storageModeShared)!
  let p = b.contents().bindMemory(to: UInt16.self, capacity: capRows * 1024)
  for row in 0..<capRows {
    let s = (row % T) * 1024, d = row * 1024
    for i in 0..<1024 { p[d + i] = src[s + i] }
  }
  return b
}
let kb = makeHalfBuf(realK), vb = makeHalfBuf(realV)
struct AttnArgs { var pos: UInt32; var stride: UInt32; var cap: UInt32; var window: UInt32 }
struct B2Args { var pos: UInt32; var stride: UInt32; var cap: UInt32; var window: UInt32; var tokens: UInt32 }
func allocate(n: Int) -> (MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer) {
  let fbytes = n * stride * 4
  let qb = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let bias = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let sink = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let gate = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let score = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let out = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
  let qp = qb.contents().bindMemory(to: Float.self, capacity: n * stride)
  let bp = bias.contents().bindMemory(to: Float.self, capacity: n * stride)
  let sp = sink.contents().bindMemory(to: Float.self, capacity: n * stride)
  let gp = gate.contents().bindMemory(to: Float.self, capacity: n * stride)
  memset(score.contents(), 0, fbytes); memset(out.contents(), 0, fbytes)
  for t in 0..<n {
    let base = t * stride
    let rt = (t % T) * 3072
    for i in 0..<3072 { qp[base + i] = realQ[rt + i] }
    for h in 0..<24 {
      for d in 0..<1024 {
        let idx = base + h * 1024 + d
        bp[idx] = Float(((t * 131 + h * 17 + d * 7) % 2001) - 1000) / 125.0
      }
      sp[base + h] = Float(((t * 7 + h * 3) % 121) - 60) / 40.0
      for i in 0..<128 {
        let idx = base + h * 128 + i
        gp[idx] = (Float(((t * 13 + h * 5 + i * 3) % 201) - 100)) / 100.0
      }
    }
  }
  return (qb, bias, sink, gate, score, out)
}
func fillArgs(_ pos: UInt32, _ win: UInt32, _ n: UInt32) -> (AttnArgs, B2Args) {
  (AttnArgs(pos: pos, stride: UInt32(stride), cap: UInt32(cap), window: win),
   B2Args(pos: pos, stride: UInt32(stride), cap: UInt32(cap), window: win, tokens: n))
}
func run(_ p: MTLComputePipelineState, grid: Int, threads: Int, bufs: [MTLBuffer], args: UnsafeRawPointer, argLen: Int, reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(args, length: argLen, index: 8)
  for _ in 0..<reps {
    e.dispatchThreadgroups(MTLSize(width: grid, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(reps)
}
func compare(n: Int, pos: UInt32, win: UInt32, timing: Bool) {
  let (qb, bias, sink, gate, score, out) = allocate(n: n)
  let bufs = [qb, kb, vb, bias, sink, gate, score, out]
  var (ba, na) = fillArgs(pos, win, UInt32(n))
  let blocksPerKv = (3 * n + 7) / 8
  let b2grid = 8 * blocksPerKv
  let baseP = n >= 128 ? pBaseCompact : pBase24
  let bgrid = n >= 128 ? 8 * n : 24 * n
  memset(out.contents(), 0, out.length); memset(score.contents(), 0, score.length)
  _ = run(baseP, grid: bgrid, threads: 256, bufs: bufs, args: &ba, argLen: MemoryLayout.size(ofValue: ba), reps: 1)
  let ref = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: n * stride), count: n * stride))
  memset(out.contents(), 0, out.length)
  _ = run(pB2, grid: b2grid, threads: 256, bufs: bufs, args: &na, argLen: MemoryLayout.size(ofValue: na), reps: 1)
  let got = Array(UnsafeBufferPointer(start: out.contents().bindMemory(to: Float.self, capacity: n * stride), count: n * stride))
  var maxRel = 0.0, maxAbs = 0.0, meanRel = 0.0
  var cnt = 0, bad = 0
  for t in 0..<n {
    let base = t * stride
    for h in 0..<24 {
      for d in 0..<128 {
        let idx = base + h * 128 + d
        let a = got[idx], b = ref[idx]
        if !a.isFinite || !b.isFinite { bad += 1; continue }
        let da = Double(a), db = Double(b)
        let diff = abs(da - db)
        let rel = diff / max(abs(db), 1e-4)
        if rel > maxRel { maxRel = rel }
        if diff > maxAbs { maxAbs = diff }
        meanRel += rel; cnt += 1
      }
    }
  }
  meanRel /= Double(max(cnt, 1))
  var line = String(format: "N=%d pos=%u win=%u max_rel=%.6g mean_rel=%.6g max_abs=%.6g bad=%d", n, pos, win, maxRel, meanRel, maxAbs, bad)
  if timing {
    _ = run(baseP, grid: bgrid, threads: 256, bufs: bufs, args: &ba, argLen: MemoryLayout.size(ofValue: ba), reps: 2)
    _ = run(pB2, grid: b2grid, threads: 256, bufs: bufs, args: &na, argLen: MemoryLayout.size(ofValue: na), reps: 2)
    let reps = n >= 128 ? 4 : 12
    var a: [Double] = [], b: [Double] = []
    for _ in 0..<4 {
      a.append(run(baseP, grid: bgrid, threads: 256, bufs: bufs, args: &ba, argLen: MemoryLayout.size(ofValue: ba), reps: reps))
      b.append(run(pB2, grid: b2grid, threads: 256, bufs: bufs, args: &na, argLen: MemoryLayout.size(ofValue: na), reps: reps))
      b.append(run(pB2, grid: b2grid, threads: 256, bufs: bufs, args: &na, argLen: MemoryLayout.size(ofValue: na), reps: reps))
      a.append(run(baseP, grid: bgrid, threads: 256, bufs: bufs, args: &ba, argLen: MemoryLayout.size(ofValue: ba), reps: reps))
    }
    let ma = a.sorted()[a.count / 2], mb = b.sorted()[b.count / 2]
    line += String(format: " base_us=%.2f b2_us=%.2f speedup=%.3fx", ma, mb, ma / mb)
  }
  print(line)
}
let nChunk = 256
for pos in [UInt32(0), 7, 255, 1023, 1024, 1280] {
  compare(n: nChunk, pos: pos, win: 1024, timing: pos == 1280)
}
for pos in [UInt32(0), 7, 255, 1023, 1024, 1280] {
  compare(n: 1, pos: pos, win: 1024, timing: pos == 1280)
}
// global window=0 check at representative positions
for pos in [UInt32(255), 1280] {
  compare(n: nChunk, pos: pos, win: 0, timing: false)
}
