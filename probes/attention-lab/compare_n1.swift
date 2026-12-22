import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1], realPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
let pB2 = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "attention_b2")!)
let cap = 1600, stride = 40960, capRows = 1600, T = 26
let raw = try! Data(contentsOf: URL(fileURLWithPath: realPath))
let qCount = T * 3072, kvCount = T * 1024
let kOff = qCount * 4
let realQ: [Float] = raw.withUnsafeBytes { Array($0.bindMemory(to: Float.self).prefix(qCount)) }
let realK: [UInt16] = raw[kOff..<(kOff + kvCount * 2)].withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
let realV: [UInt16] = raw[(kOff + kvCount * 2)..<(kOff + kvCount * 4)].withUnsafeBytes { Array($0.bindMemory(to: UInt16.self)) }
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
struct B2Args { var pos: UInt32; var stride: UInt32; var cap: UInt32; var window: UInt32; var tokens: UInt32 }
let n = 256, fbytes = n * stride * 4
let qb = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let bias = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let sink = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let gate = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let score = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let outChunk = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let outOne = dev.makeBuffer(length: fbytes, options: .storageModeShared)!
let qp = qb.contents().bindMemory(to: Float.self, capacity: n * stride)
let bp = bias.contents().bindMemory(to: Float.self, capacity: n * stride)
let sp = sink.contents().bindMemory(to: Float.self, capacity: n * stride)
let gp = gate.contents().bindMemory(to: Float.self, capacity: n * stride)
for t in 0..<n {
  let base = t * stride, rt = (t % T) * 3072
  for i in 0..<3072 { qp[base + i] = realQ[rt + i] }
  for h in 0..<24 {
    for d in 0..<1024 { bp[base + h * 1024 + d] = Float(((t * 131 + h * 17 + d * 7) % 2001) - 1000) / 125.0 }
    sp[base + h] = Float(((t * 7 + h * 3) % 121) - 60) / 40.0
    for i in 0..<128 { gp[base + h * 128 + i] = Float(((t * 13 + h * 5 + i * 3) % 201) - 100) / 100.0 }
  }
}
func runChunk(pos: UInt32, win: UInt32) {
  memset(outChunk.contents(), 0, fbytes); memset(outOne.contents(), 0, fbytes)
  let blocks = (3 * n + 7) / 8
  var args = B2Args(pos: pos, stride: UInt32(stride), cap: UInt32(cap), window: win, tokens: UInt32(n))
  let bufs = [qb, kb, vb, bias, sink, gate, score, outChunk]
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pB2)
  for (i, b) in bufs.enumerated() { e.setBuffer(b, offset: 0, index: i) }
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
  e.dispatchThreadgroups(MTLSize(width: 8 * blocks, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}
func runOneForAllTokens(pos: UInt32, win: UInt32) {
  let blocks: UInt32 = 1
  let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pB2)
  e.setBuffer(kb, offset: 0, index: 1); e.setBuffer(vb, offset: 0, index: 2)
  for t in 0..<n {
    let off = t * stride * 4
    e.setBuffer(qb, offset: off, index: 0)
    e.setBuffer(bias, offset: off, index: 3)
    e.setBuffer(sink, offset: off, index: 4)
    e.setBuffer(gate, offset: off, index: 5)
    e.setBuffer(score, offset: 0, index: 6)
    e.setBuffer(outOne, offset: off, index: 7)
    var args = B2Args(pos: pos + UInt32(t), stride: UInt32(stride), cap: UInt32(cap), window: win, tokens: 1)
    e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
    e.dispatchThreadgroups(MTLSize(width: 8 * Int(blocks), height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
}
let cases: [(String, [UInt32])] = [
  ("local", [0, 7, 255, 1023, 1024, 1280, 1270]),
  ("global", [0, 7, 255, 1023, 1024, 1280, 1270])
]
for (label, positions) in cases {
  let win: UInt32 = label == "local" ? 1024 : 0
  for pos in positions {
    runChunk(pos: pos, win: win)
    runOneForAllTokens(pos: pos, win: win)
    let cbuf = outChunk.contents().bindMemory(to: UInt32.self, capacity: n * stride)
    let obuf = outOne.contents().bindMemory(to: UInt32.self, capacity: n * stride)
    var diffs = 0, first = ""
    for t in 0..<n {
      let base = t * stride
      for i in 0..<3072 {
        if cbuf[base + i] != obuf[base + i] {
          diffs += 1
          if first.isEmpty {
            let h = i / 128, d = i % 128
            first = String(format: "first diff t=%d h=%d d=%d chunk=%08x one=%08x", t, h, d, cbuf[base+i], obuf[base+i])
          }
        }
      }
    }
    print("\(label) pos=\(pos) tokens=\(n) differing_cells=\(diffs) \(first)")
  }
}
