// Production-style head-screen runtime: 5-bit fast-packed screen -> parallel reduce ->
// indirect gather, with NaN/Inf/overflow fallback to the full bf16 head.
// Batches up to B tokens in one command buffer to amortize host sync/fallback checks.
// Usage: head_screen_cli lib.metallib table_dir model.safetensors h.bin out_tokens.bin
//        [greedy|final] [T] [seed] [out_counts.bin] [out_fallback.bin] [batch]
import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
guard args.count >= 7 else {
  print("usage: head_screen_cli lib table_dir model h.bin out_tokens.bin [greedy|final] [T] [seed] [out_counts.bin] [out_fallback.bin] [batch]")
  exit(2)
}
let libPath = args[1], tableDir = args[2], modelPath = args[3], hPath = args[4], outTokens = args[5]
let mode = args.count > 6 ? args[6] : "greedy"
let Tval = args.count > 7 ? (Float(args[7]) ?? 1.0) : 1.0
let seed = args.count > 8 ? (UInt32(args[8]) ?? 0) : 0
let outCounts = args.count > 9 ? args[9] : ""
let outFallback = args.count > 10 ? args[10] : ""
let batchSize = args.count > 11 ? max(1, min(64, Int(args[11]) ?? 16)) : 16
precondition(Tval > 0)

let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
  guard let fn = lib.makeFunction(name: name) else { print("NO_FN \(name)"); exit(2) }
  return try! dev.makeComputePipelineState(function: fn)
}
let pScreen = pipe("head_screen5f")
let pScreenFinal = pipe("head_screen5f_final")
let pReduce = pipe("head_max_partial")
let pCompact = pipe("head_compact")
let pBase = pipe("head_baseline")
let pBaseFinal = pipe("head_baseline_final")
let pGather = pipe("head_gather")
let pGatherFinal = pipe("head_gather_final")
let q = dev.makeCommandQueue()!

let metaData = try! Data(contentsOf: URL(fileURLWithPath: tableDir + "/meta.json"))
let meta = try! JSONSerialization.jsonObject(with: metaData) as! [String: Any]
let D = meta["D"] as! Int
let rows = meta["rows"] as! Int
let nb = meta["nb"] as! Int
let cap = 16384

func loadBuf(_ path: String, _ bytes: Int) -> MTLBuffer {
  let d = try! Data(contentsOf: URL(fileURLWithPath: path))
  precondition(d.count == bytes, "size \(path): \(d.count) != \(bytes)")
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  d.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, bytes) }
  return b
}
let hData = try! Data(contentsOf: URL(fileURLWithPath: hPath))
precondition(hData.count % (D * 4) == 0)
let T = hData.count / (D * 4)
let hb = loadBuf(hPath, T * D * 4)
let codesb = loadBuf(tableDir + "/codes.bin", rows * nb * 20)
let scalesb = loadBuf(tableDir + "/scales.bin", rows * nb * 2)
let errb = loadBuf(tableDir + "/rowerr.bin", rows * 4)
let rawb: MTLBuffer = {
  let fh = try! FileHandle(forReadingFrom: URL(fileURLWithPath: modelPath))
  let hdrLen = fh.readData(ofLength: 8).withUnsafeBytes { $0.load(as: UInt64.self) }
  let hdrData = fh.readData(ofLength: Int(hdrLen))
  let hdr = try! JSONSerialization.jsonObject(with: hdrData) as! [String: Any]
  let key = hdr.keys.first { $0.hasSuffix("unembed.weight") }!
  let offs = (hdr[key] as! [String: Any])["data_offsets"] as! [Int]
  let base = 8 + Int(hdrLen)
  fh.seek(toFileOffset: UInt64(base + offs[0]))
  let bytes = rows * D * 2
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  var done = 0
  while done < bytes {
    let n = min(64 << 20, bytes - done)
    let d = fh.readData(ofLength: n)
    precondition(d.count == n)
    d.withUnsafeBytes { memcpy(b.contents().advanced(by: done), $0.baseAddress!, n) }
    done += n
  }
  try? fh.close()
  return b
}()

// Shared full-head fallback outputs.
let logitsb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let finalb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let logitsp = logitsb.contents().bindMemory(to: Float.self, capacity: rows)
let finalp = finalb.contents().bindMemory(to: Float.self, capacity: rows)

// Per-slot buffers for batched independent token pipelines.
var lowSlots: [MTLBuffer] = [], highSlots: [MTLBuffer] = [], idsSlots: [MTLBuffer] = []
var countSlots: [MTLBuffer] = [], loOutSlots: [MTLBuffer] = [], partialSlots: [MTLBuffer] = []
var fallbackSlots: [MTLBuffer] = [], candSlots: [MTLBuffer] = []
for _ in 0..<batchSize {
  lowSlots.append(dev.makeBuffer(length: rows * 4, options: .storageModeShared)!)
  highSlots.append(dev.makeBuffer(length: rows * 4, options: .storageModeShared)!)
  idsSlots.append(dev.makeBuffer(length: cap * 4, options: .storageModeShared)!)
  countSlots.append(dev.makeBuffer(length: 12, options: .storageModeShared)!)
  loOutSlots.append(dev.makeBuffer(length: 4, options: .storageModeShared)!)
  partialSlots.append(dev.makeBuffer(length: 128 * 4, options: .storageModeShared)!)
  fallbackSlots.append(dev.makeBuffer(length: 4, options: .storageModeShared)!)
  candSlots.append(dev.makeBuffer(length: cap * 4, options: .storageModeShared)!)
  let cp = countSlots.last!.contents().bindMemory(to: UInt32.self, capacity: 3)
  cp[1] = 1; cp[2] = 1
}

let hp = hb.contents().bindMemory(to: Float.self, capacity: T * D)
var hnorm = [Float](repeating: 0, count: T)
var hfinite = [Bool](repeating: true, count: T)
for t in 0..<T {
  var s = 0.0
  for k in 0..<D {
    let v = hp[t * D + k]
    if !v.isFinite { hfinite[t] = false }
    let vd = Double(v); s += vd * vd
  }
  let nudge = 1.0 / 1099511627776.0  // 2^-40 > 2303*2^-53 double-sum bound
  hnorm[t] = Float((s * (1.0 + nudge)).squareRoot()).nextUp
}

let isFinal = (mode == "final")
func encScreen(_ e: MTLComputeCommandEncoder, _ slot: Int, _ t: Int) {
  e.setComputePipelineState(isFinal ? pScreenFinal : pScreen)
  e.setBuffer(codesb, offset: 0, index: 0)
  e.setBuffer(scalesb, offset: 0, index: 1)
  e.setBuffer(errb, offset: 0, index: 2)
  e.setBuffer(hb, offset: t * D * 4, index: 3)
  e.setBuffer(lowSlots[slot], offset: 0, index: 4)
  e.setBuffer(highSlots[slot], offset: 0, index: 5)
  var rr = UInt32(rows), nbb = UInt32(nb), hn = hnorm[t]
  e.setBytes(&rr, length: 4, index: 6)
  e.setBytes(&nbb, length: 4, index: 7)
  e.setBytes(&hn, length: 4, index: 8)
  if isFinal {
    var pos = UInt32(t), sd = seed
    var invT = 1.0 / Tval
    e.setBytes(&pos, length: 4, index: 9)
    e.setBytes(&sd, length: 4, index: 10)
    e.setBytes(&invT, length: 4, index: 11)
  }
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}
func encReduce(_ e: MTLComputeCommandEncoder, _ slot: Int) {
  let ng = 128, nt = 256
  e.setComputePipelineState(pReduce)
  e.setBuffer(lowSlots[slot], offset: 0, index: 0)
  e.setBuffer(partialSlots[slot], offset: 0, index: 1)
  e.setBuffer(countSlots[slot], offset: 0, index: 2)
  var rr = UInt32(rows)
  e.setBytes(&rr, length: 4, index: 3)
  e.setBuffer(fallbackSlots[slot], offset: 0, index: 4)
  e.dispatchThreadgroups(MTLSize(width: ng, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: nt, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  e.setComputePipelineState(pCompact)
  e.setBuffer(highSlots[slot], offset: 0, index: 0)
  e.setBuffer(partialSlots[slot], offset: 0, index: 1)
  e.setBuffer(idsSlots[slot], offset: 0, index: 2)
  e.setBuffer(countSlots[slot], offset: 0, index: 3)
  e.setBuffer(loOutSlots[slot], offset: 0, index: 4)
  var rr2 = UInt32(rows), cc = UInt32(cap), ngg = UInt32(ng)
  e.setBytes(&rr2, length: 4, index: 5)
  e.setBytes(&cc, length: 4, index: 6)
  e.setBytes(&ngg, length: 4, index: 7)
  e.setBuffer(lowSlots[slot], offset: 0, index: 8)
  e.setBuffer(fallbackSlots[slot], offset: 0, index: 9)
  e.dispatchThreadgroups(MTLSize(width: ng, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: nt, height: 1, depth: 1))
}
func encGatherIndirect(_ e: MTLComputeCommandEncoder, _ slot: Int, _ t: Int) {
  e.setComputePipelineState(isFinal ? pGatherFinal : pGather)
  e.setBuffer(rawb, offset: 0, index: 0)
  e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(idsSlots[slot], offset: 0, index: 2)
  e.setBuffer(countSlots[slot], offset: 0, index: 3)
  e.setBuffer(candSlots[slot], offset: 0, index: 4)
  var kk = UInt32(D)
  e.setBytes(&kk, length: 4, index: 5)
  if isFinal {
    var pos = UInt32(t), sd = seed
    var invT = 1.0 / Tval
    e.setBytes(&pos, length: 4, index: 6)
    e.setBytes(&sd, length: 4, index: 7)
    e.setBytes(&invT, length: 4, index: 8)
  }
  e.dispatchThreadgroups(indirectBuffer: countSlots[slot], indirectBufferOffset: 0,
                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}
func runFullBaseline(_ t: Int) -> UInt32 {
  let cmd = q.makeCommandBuffer()!
  let e = cmd.makeComputeCommandEncoder()!
  if isFinal {
    e.setComputePipelineState(pBaseFinal)
    e.setBuffer(rawb, offset: 0, index: 0)
    e.setBuffer(hb, offset: t * D * 4, index: 1)
    e.setBuffer(finalb, offset: 0, index: 2)
    var kk = UInt32(D), pos = UInt32(t), sd = seed
    var invT = 1.0 / Tval
    e.setBytes(&kk, length: 4, index: 3)
    e.setBytes(&pos, length: 4, index: 4)
    e.setBytes(&sd, length: 4, index: 5)
    e.setBytes(&invT, length: 4, index: 6)
  } else {
    e.setComputePipelineState(pBase)
    e.setBuffer(rawb, offset: 0, index: 0)
    e.setBuffer(hb, offset: t * D * 4, index: 1)
    e.setBuffer(logitsb, offset: 0, index: 2)
    var kk = UInt32(D)
    e.setBytes(&kk, length: 4, index: 3)
  }
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  let src = isFinal ? finalp : logitsp
  var win = 0
  var best = -Float.infinity
  for i in 0..<rows { let v = src[i]; if v > best { best = v; win = i } }
  return UInt32(win)
}

var tokens = [UInt32](repeating: 0, count: T)
var counts = [UInt32](repeating: 0, count: T)
var fallbacks = [UInt8](repeating: 0, count: T)
var fallbackCount = 0
var totalWall = 0.0
var totalGpu = 0.0
let tAll0 = CFAbsoluteTimeGetCurrent()
var tStart = 0
while tStart < T {
  let nSlots = min(batchSize, T - tStart)
  var manual = [Bool](repeating: false, count: nSlots)
  let cmd = q.makeCommandBuffer()!
  var anyWork = false
  for j in 0..<nSlots {
    let t = tStart + j
    if !hfinite[t] { manual[j] = true; continue }
    anyWork = true
    let e1 = cmd.makeComputeCommandEncoder()!
    encScreen(e1, j, t); e1.endEncoding()
    let e2 = cmd.makeComputeCommandEncoder()!
    encReduce(e2, j); e2.endEncoding()
    let e3 = cmd.makeComputeCommandEncoder()!
    encGatherIndirect(e3, j, t); e3.endEncoding()
  }
  if anyWork {
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    totalWall += CFAbsoluteTimeGetCurrent() - t0
    totalGpu += cmd.gpuEndTime - cmd.gpuStartTime
  }
  for j in 0..<nSlots {
    let t = tStart + j
    if manual[j] {
      tokens[t] = runFullBaseline(t)
      fallbacks[t] = 1; fallbackCount += 1
      continue
    }
    let cp = countSlots[j].contents().bindMemory(to: UInt32.self, capacity: 3)
    let fp = fallbackSlots[j].contents().bindMemory(to: UInt32.self, capacity: 1)
    let ip = idsSlots[j].contents().bindMemory(to: UInt32.self, capacity: cap)
    let candp = candSlots[j].contents().bindMemory(to: Float.self, capacity: cap)
    let n = Int(cp[0])
    counts[t] = UInt32(n)
    if fp[0] != 0 || n > cap || n == 0 {
      tokens[t] = runFullBaseline(t)
      fallbacks[t] = 1; fallbackCount += 1
    } else {
      var bestJ = 0
      var best = -Float.infinity
      for k in 0..<n {
        let v = candp[k]
        if v > best { best = v; bestJ = k }
      }
      tokens[t] = ip[bestJ]
    }
  }
  tStart += nSlots
}
let totalMs = (CFAbsoluteTimeGetCurrent() - tAll0) * 1000.0
tokens.withUnsafeBytes { d in try! Data(d).write(to: URL(fileURLWithPath: outTokens)) }
if !outCounts.isEmpty { counts.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: outCounts)) } }
if !outFallback.isEmpty { fallbacks.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: outFallback)) } }
print(String(format: "RUNTIME mode=%@ positions=%d fallback=%d batch=%d parallel_gpu_us=%.1f parallel_wall_us=%.1f total_ms=%.1f",
             mode, T, fallbackCount, batchSize, totalGpu / Double(T) * 1e6, totalWall / Double(T) * 1e6, totalMs))
