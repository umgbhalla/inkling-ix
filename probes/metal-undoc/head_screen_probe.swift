import Foundation
import Metal
setbuf(stdout, nil)

let libPath = CommandLine.arguments[1]
let outDir = CommandLine.arguments[2]
let modelPath = CommandLine.arguments[3]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
  guard let fn = lib.makeFunction(name: name) else { print("NO_FN \(name)"); exit(2) }
  return try! dev.makeComputePipelineState(function: fn)
}
let pScreen = pipe("head_screen")
let pScreen8 = pipe("head_screen8")
let pScreen5f = pipe("head_screen5f")
let pReduce = pipe("head_reduce")
let pMaxPart = pipe("head_max_partial")
let pCompact = pipe("head_compact")
let pBase = pipe("head_baseline")
let pGather = pipe("head_gather")
let q = dev.makeCommandQueue()!

let metaData = try! Data(contentsOf: URL(fileURLWithPath: outDir + "/meta.json"))
let meta = try! JSONSerialization.jsonObject(with: metaData) as! [String: Any]
let T = meta["T"] as! Int
let D = meta["D"] as! Int
let rows = meta["rows"] as! Int
let nb = meta["nb"] as! Int
let cap = 16384

func loadBuf(_ name: String, _ bytes: Int) -> MTLBuffer {
  let url = URL(fileURLWithPath: outDir + "/" + name)
  let d = try! Data(contentsOf: url)
  precondition(d.count == bytes, "size \(name) \(d.count) != \(bytes)")
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  d.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, bytes) }
  return b
}
let hb = loadBuf("h.bin", T * D * 4)
let codesb = loadBuf("codes.bin", rows * nb * 20)
let codes8b = loadBuf("codes8.bin", rows * D)
let scalesb = loadBuf("scales.bin", rows * nb * 2)
let errb = loadBuf("rowerr.bin", rows * 4)
let lowb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let highb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let logitsb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let idsb = dev.makeBuffer(length: cap * 4, options: .storageModeShared)!
let countb = dev.makeBuffer(length: 12, options: .storageModeShared)!
let loOutb = dev.makeBuffer(length: 4, options: .storageModeShared)!
let partialb = dev.makeBuffer(length: 128 * 4, options: .storageModeShared)!
let candLogitsb = dev.makeBuffer(length: cap * 4, options: .storageModeShared)!

// Load raw unembed BF16 rows from safetensors.
let rawb: MTLBuffer = {
  let fh = try! FileHandle(forReadingFrom: URL(fileURLWithPath: modelPath))
  let lenData = fh.readData(ofLength: 8)
  let hdrLen = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
  let hdrData = fh.readData(ofLength: Int(hdrLen))
  let hdr = try! JSONSerialization.jsonObject(with: hdrData) as! [String: Any]
  let key = hdr.keys.first { $0.hasSuffix("unembed.weight") }!
  let item = hdr[key] as! [String: Any]
  let offs = item["data_offsets"] as! [Int]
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

let hp = hb.contents().bindMemory(to: Float.self, capacity: T * D)
var hnorm = [Float](repeating: 0, count: T)
for t in 0..<T {
  var s = 0.0
  for k in 0..<D { let v = Double(hp[t * D + k]); s += v * v }
  // outward-rounded upper bound for ||h||_2 (nextUp after double->float conversion)
  hnorm[t] = Float(s.squareRoot()).nextUp
}
let countp = countb.contents().bindMemory(to: UInt32.self, capacity: 3)
countp[1] = 1; countp[2] = 1
let logitsp = logitsb.contents().bindMemory(to: Float.self, capacity: rows)
let idsp = idsb.contents().bindMemory(to: UInt32.self, capacity: cap)
let candp = candLogitsb.contents().bindMemory(to: Float.self, capacity: cap)

func encScreen(_ e: MTLComputeCommandEncoder, _ t: Int) {
  e.setComputePipelineState(pScreen)
  e.setBuffer(codesb, offset: 0, index: 0)
  e.setBuffer(scalesb, offset: 0, index: 1)
  e.setBuffer(errb, offset: 0, index: 2)
  e.setBuffer(hb, offset: t * D * 4, index: 3)
  e.setBuffer(lowb, offset: 0, index: 4)
  e.setBuffer(highb, offset: 0, index: 5)
  var rr = UInt32(rows), nbb = UInt32(nb), hn = hnorm[t]
  e.setBytes(&rr, length: 4, index: 6)
  e.setBytes(&nbb, length: 4, index: 7)
  e.setBytes(&hn, length: 4, index: 8)
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}
func encScreen8(_ e: MTLComputeCommandEncoder, _ t: Int) {
  e.setComputePipelineState(pScreen8)
  e.setBuffer(codes8b, offset: 0, index: 0)
  e.setBuffer(scalesb, offset: 0, index: 1)
  e.setBuffer(errb, offset: 0, index: 2)
  e.setBuffer(hb, offset: t * D * 4, index: 3)
  e.setBuffer(lowb, offset: 0, index: 4)
  e.setBuffer(highb, offset: 0, index: 5)
  var rr = UInt32(rows), nbb = UInt32(nb), hn = hnorm[t]
  e.setBytes(&rr, length: 4, index: 6)
  e.setBytes(&nbb, length: 4, index: 7)
  e.setBytes(&hn, length: 4, index: 8)
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}
func encScreen5f(_ e: MTLComputeCommandEncoder, _ t: Int) {
  e.setComputePipelineState(pScreen5f)
  e.setBuffer(codesb, offset: 0, index: 0)
  e.setBuffer(scalesb, offset: 0, index: 1)
  e.setBuffer(errb, offset: 0, index: 2)
  e.setBuffer(hb, offset: t * D * 4, index: 3)
  e.setBuffer(lowb, offset: 0, index: 4)
  e.setBuffer(highb, offset: 0, index: 5)
  var rr = UInt32(rows), nbb = UInt32(nb), hn = hnorm[t]
  e.setBytes(&rr, length: 4, index: 6)
  e.setBytes(&nbb, length: 4, index: 7)
  e.setBytes(&hn, length: 4, index: 8)
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
}
func encReduceOld(_ e: MTLComputeCommandEncoder) {
  e.setComputePipelineState(pReduce)
  e.setBuffer(lowb, offset: 0, index: 0)
  e.setBuffer(highb, offset: 0, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2)
  e.setBuffer(countb, offset: 0, index: 3)
  e.setBuffer(loOutb, offset: 0, index: 4)
  var rr = UInt32(rows), cc = UInt32(cap)
  e.setBytes(&rr, length: 4, index: 5)
  e.setBytes(&cc, length: 4, index: 6)
  e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
}
func encReduce(_ e: MTLComputeCommandEncoder) {
  let ng = 128, nt = 256
  e.setComputePipelineState(pMaxPart)
  e.setBuffer(lowb, offset: 0, index: 0)
  e.setBuffer(partialb, offset: 0, index: 1)
  e.setBuffer(countb, offset: 0, index: 2)
  var rr = UInt32(rows)
  e.setBytes(&rr, length: 4, index: 3)
  e.dispatchThreadgroups(MTLSize(width: ng, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: nt, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  e.setComputePipelineState(pCompact)
  e.setBuffer(highb, offset: 0, index: 0)
  e.setBuffer(partialb, offset: 0, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2)
  e.setBuffer(countb, offset: 0, index: 3)
  e.setBuffer(loOutb, offset: 0, index: 4)
  var rr2 = UInt32(rows), cc = UInt32(cap), ngg = UInt32(ng)
  e.setBytes(&rr2, length: 4, index: 5)
  e.setBytes(&cc, length: 4, index: 6)
  e.setBytes(&ngg, length: 4, index: 7)
  e.dispatchThreadgroups(MTLSize(width: ng, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: nt, height: 1, depth: 1))
}
func encBase(_ e: MTLComputeCommandEncoder, _ t: Int) {
  e.setComputePipelineState(pBase)
  e.setBuffer(rawb, offset: 0, index: 0)
  e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(logitsb, offset: 0, index: 2)
  var kk = UInt32(D)
  e.setBytes(&kk, length: 4, index: 3)
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}
func encGather(_ e: MTLComputeCommandEncoder, _ t: Int, _ n: Int) {
  e.setComputePipelineState(pGather)
  e.setBuffer(rawb, offset: 0, index: 0)
  e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2)
  e.setBuffer(countb, offset: 0, index: 3)
  e.setBuffer(candLogitsb, offset: 0, index: 4)
  var kk = UInt32(D)
  e.setBytes(&kk, length: 4, index: 5)
  e.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1),
                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}

func encGatherIndirect(_ e: MTLComputeCommandEncoder, _ t: Int) {
  e.setComputePipelineState(pGather)
  e.setBuffer(rawb, offset: 0, index: 0)
  e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2)
  e.setBuffer(countb, offset: 0, index: 3)
  e.setBuffer(candLogitsb, offset: 0, index: 4)
  var kk = UInt32(D)
  e.setBytes(&kk, length: 4, index: 5)
  e.dispatchThreadgroups(indirectBuffer: countb, indirectBufferOffset: 0,
                         threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
}

// Correctness + GPU-timed per-position pass.
var counts: [Int] = []
var kept = 0, bitExactAll = 0, topOk = 0, fallback = 0, candTotal = 0
var tScreen = 0.0, tReduce = 0.0, tBase = 0.0, tGather = 0.0
for t in 0..<T {
  countp[0] = 0
  var sTime = 0.0, rTime = 0.0, bTime = 0.0, gTime = 0.0
  // screen
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encScreen(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    sTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  // reduce
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encReduce(e); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    rTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  let n = Int(countp[0])
  counts.append(n)
  if n > cap { fallback += 1 }
  let ng = min(n, cap)
  // baseline
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encBase(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    bTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  var win = 0
  var best = -Float.infinity
  for i in 0..<rows {
    let v = logitsp[i]
    if v > best { best = v; win = i }
  }
  // gather survivors
  if ng > 0 {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encGather(e, t, ng); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    gTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  var found = false
  var bad = 0
  var bestCand = -Float.infinity
  var bestCandId = -1
  for j in 0..<ng {
    let id = Int(idsp[j])
    if id == win { found = true }
    if candp[j].bitPattern != logitsp[id].bitPattern { bad += 1 }
    if j == 0 || candp[j] > bestCand { bestCand = candp[j]; bestCandId = id }
  }
  if found { kept += 1 }
  if bad == 0 { bitExactAll += 1 }
  if bestCandId == win { topOk += 1 }
  candTotal += n
  tScreen += sTime; tReduce += rTime; tBase += bTime; tGather += gTime
}
let sc = counts.sorted()
func pct(_ p: Double) -> Int { sc[min(sc.count - 1, Int(Double(sc.count - 1) * p))] }
print(String(format: "HEADSCREEN positions=%d rows=%d table_MB=%.1f hnorm_med=%.1f", T, rows, Double(rows * (nb * 20 + nb * 2)) / 1e6, meta["h_median_norm"] as! Double))
print("CANDIDATES median=\(pct(0.5)) p90=\(pct(0.9)) max=\(sc.last!) mean=\(Double(candTotal) / Double(T)) fallback_over_cap=\(fallback) kept_winner=\(kept)/\(T) gather_bit_exact=\(bitExactAll)/\(T) top1_agree=\(topOk)/\(T)")
print(String(format: "GPU_PER_POS screen_us=%.1f reduce_us=%.1f baseline_us=%.1f gather_us=%.1f total_head_us=%.1f baseline_over_total=%.2fx",
              tScreen / Double(T) * 1e6, tReduce / Double(T) * 1e6, tBase / Double(T) * 1e6,
              tGather / Double(T) * 1e6, (tScreen + tReduce + tGather) / Double(T) * 1e6,
              tBase / max(tScreen + tReduce + tGather, 1e-9)))

// Variant 2: unpacked-byte 5-bit codes (490 MB table, minimal decode).
var counts8: [Int] = []
var kept8 = 0, bitExact8 = 0, topOk8 = 0, fallback8 = 0, candTotal8 = 0
var tScreen8 = 0.0, tReduce8 = 0.0, tBase8 = 0.0, tGather8 = 0.0
for t in 0..<T {
  countp[0] = 0
  var sTime = 0.0, rTime = 0.0, bTime = 0.0, gTime = 0.0
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encScreen8(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    sTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encReduce(e); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    rTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  let n = Int(countp[0])
  counts8.append(n)
  if n > cap { fallback8 += 1 }
  let ng = min(n, cap)
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encBase(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    bTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  var win = 0
  var best = -Float.infinity
  for i in 0..<rows {
    let v = logitsp[i]
    if v > best { best = v; win = i }
  }
  if ng > 0 {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encGather(e, t, ng); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
    gTime = cmd.gpuEndTime - cmd.gpuStartTime
  }
  var found = false
  var bad = 0
  var bestCand = -Float.infinity
  var bestCandId = -1
  for j in 0..<ng {
    let id = Int(idsp[j])
    if id == win { found = true }
    if candp[j].bitPattern != logitsp[id].bitPattern { bad += 1 }
    if j == 0 || candp[j] > bestCand { bestCand = candp[j]; bestCandId = id }
  }
  if found { kept8 += 1 }
  if bad == 0 { bitExact8 += 1 }
  if bestCandId == win { topOk8 += 1 }
  candTotal8 += n
  tScreen8 += sTime; tReduce8 += rTime; tBase8 += bTime; tGather8 += gTime
}
let sc8 = counts8.sorted()
func pct8(_ p: Double) -> Int { sc8[min(sc8.count - 1, Int(Double(sc8.count - 1) * p))] }
print("CANDIDATES8 median=\(pct8(0.5)) p90=\(pct8(0.9)) max=\(sc8.last!) mean=\(Double(candTotal8) / Double(T)) fallback_over_cap=\(fallback8) kept_winner=\(kept8)/\(T) gather_bit_exact=\(bitExact8)/\(T) top1_agree=\(topOk8)/\(T)")
print(String(format: "GPU_PER_POS8 screen_us=%.1f reduce_us=%.1f baseline_us=%.1f gather_us=%.1f total_head_us=%.1f baseline_over_total=%.2fx",
              tScreen8 / Double(T) * 1e6, tReduce8 / Double(T) * 1e6, tBase8 / Double(T) * 1e6,
              tGather8 / Double(T) * 1e6, (tScreen8 + tReduce8 + tGather8) / Double(T) * 1e6,
              tBase8 / max(tScreen8 + tReduce8 + tGather8, 1e-9)))

// Variant 3: fast packed 5-bit screen (4 lanes/block, 8 codes/lane).
var countsF: [Int] = []
var keptF = 0, bitExactF = 0, topOkF = 0, fallbackF = 0, candTotalF = 0
for t in 0..<T {
  countp[0] = 0
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encScreen5f(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  }
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encReduce(e); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  }
  let n = Int(countp[0])
  countsF.append(n)
  if n > cap { fallbackF += 1 }
  let ng = min(n, cap)
  do {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encBase(e, t); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  }
  var win = 0
  var best = -Float.infinity
  for i in 0..<rows {
    let v = logitsp[i]
    if v > best { best = v; win = i }
  }
  if ng > 0 {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encGather(e, t, ng); e.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  }
  var found = false
  var bad = 0
  var bestCand = -Float.infinity
  var bestCandId = -1
  for j in 0..<ng {
    let id = Int(idsp[j])
    if id == win { found = true }
    if candp[j].bitPattern != logitsp[id].bitPattern { bad += 1 }
    if j == 0 || candp[j] > bestCand { bestCand = candp[j]; bestCandId = id }
  }
  if found { keptF += 1 }
  if bad == 0 { bitExactF += 1 }
  if bestCandId == win { topOkF += 1 }
  candTotalF += n
}
let scF = countsF.sorted()
func pctF(_ p: Double) -> Int { scF[min(scF.count - 1, Int(Double(scF.count - 1) * p))] }
print("CANDIDATES5F median=\(pctF(0.5)) p90=\(pctF(0.9)) max=\(scF.last!) mean=\(Double(candTotalF) / Double(T)) fallback_over_cap=\(fallbackF) kept_winner=\(keptF)/\(T) gather_bit_exact=\(bitExactF)/\(T) top1_agree=\(topOkF)/\(T)")

// Single-command-buffer pipeline variant8 (screen -> reduce -> gather with fixed launch grid).
do {
  let launch = 0
  var keptP = 0, bitExactP = 0, topOkP = 0, overLaunch = 0, candP = 0
  var wallP = 0.0, wallB = 0.0, gpuP = 0.0, gpuB = 0.0
  var countsP: [Int] = []
  for t in 0..<T {
    countp[0] = 0
    let cmd = q.makeCommandBuffer()!
    let e1 = cmd.makeComputeCommandEncoder()!
    encScreen8(e1, t); e1.endEncoding()
    let e2 = cmd.makeComputeCommandEncoder()!
    encReduce(e2); e2.endEncoding()
    let e3 = cmd.makeComputeCommandEncoder()!
    encGatherIndirect(e3, t); e3.endEncoding()
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    wallP += CFAbsoluteTimeGetCurrent() - t0
    gpuP += cmd.gpuEndTime - cmd.gpuStartTime
    let n = Int(countp[0])
    countsP.append(n); candP += n
    if n > cap { overLaunch += 1 }
    let ng = min(n, cap)
    let bcmd = q.makeCommandBuffer()!
    let be = bcmd.makeComputeCommandEncoder()!
    encBase(be, t); be.endEncoding()
    let tb0 = CFAbsoluteTimeGetCurrent()
    bcmd.commit(); bcmd.waitUntilCompleted()
    wallB += CFAbsoluteTimeGetCurrent() - tb0
    gpuB += bcmd.gpuEndTime - bcmd.gpuStartTime
    var win = 0
    var best = -Float.infinity
    for i in 0..<rows { let v = logitsp[i]; if v > best { best = v; win = i } }
    var found = false, bad = 0, bestCandId = -1
    var bestCand = -Float.infinity
    for j in 0..<ng {
      let id = Int(idsp[j])
      if id == win { found = true }
      if candp[j].bitPattern != logitsp[id].bitPattern { bad += 1 }
      if j == 0 || candp[j] > bestCand { bestCand = candp[j]; bestCandId = id }
    }
    if found { keptP += 1 }
    if bad == 0 { bitExactP += 1 }
    if bestCandId == win { topOkP += 1 }
  }
  let scp = countsP.sorted()
  let med = scp[scp.count / 2]
  print(String(format: "PIPELINE8 positions=%d indirect=1 median=%d mean=%.1f over_cap=%d kept=%d/%d bitexact=%d/%d top1=%d/%d total_wall_ms=%.2f baseline_wall_ms=%.2f wall_ratio=%.2fx gpu_pipe_ms=%.2f gpu_base_ms=%.2f gpu_ratio=%.2fx",
               T, med, Double(candP) / Double(T), overLaunch, keptP, T, bitExactP, T, topOkP, T,
               wallP * 1000, wallB * 1000, wallB / wallP,
               gpuP * 1000, gpuB * 1000, gpuB / gpuP))
}

// Kernel-only batched interleaved A/B timing (t=0).
do {
  let reps = 8
  var tb: [Double] = [], ts: [Double] = [], ts8: [Double] = [], tsf: [Double] = []
  func batch(_ which: Int) -> Double {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    for _ in 0..<reps {
      if which == 0 { encBase(e, 0) } else if which == 1 { encScreen(e, 0) } else if which == 2 { encScreen8(e, 0) } else { encScreen5f(e, 0) }
    }
    e.endEncoding()
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) / Double(reps)
  }
  _ = batch(0); _ = batch(1); _ = batch(2); _ = batch(3)
  for _ in 0..<5 {
    tb.append(batch(0)); ts.append(batch(1)); ts8.append(batch(2)); tsf.append(batch(3))
    tsf.append(batch(3)); ts8.append(batch(2)); ts.append(batch(1)); tb.append(batch(0))
  }
  let mb = tb.sorted()[tb.count / 2], ms = ts.sorted()[ts.count / 2], ms8 = ts8.sorted()[ts8.count / 2], msf = tsf.sorted()[tsf.count / 2]
  let rawGB = Double(rows) * Double(D) * 2 / 1e9
  let tabGB = Double(rows) * Double(nb * 20 + nb * 2) / 1e9
  let tab8GB = Double(rows) * Double(D + nb * 2) / 1e9
  print(String(format: "KERNEL_AB baseline_us=%.1f (%.0f GB/s) screen5_us=%.1f (%.0f GB/s) screen8_us=%.1f (%.0f GB/s) screen5f_us=%.1f (%.0f GB/s) base/s5=%.2fx base/s8=%.2fx base/s5f=%.2fx",
               mb * 1e6, rawGB / mb, ms * 1e6, tabGB / ms, ms8 * 1e6, tab8GB / ms8, msf * 1e6, tabGB / msf, mb / ms, mb / ms8, mb / msf))
  // batched reduce and gather
  func batchReduce() -> Double {
    let r = 20
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    for _ in 0..<r { encReduce(e) }
    e.endEncoding()
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) / Double(r)
  }
  var trs: [Double] = []
  for _ in 0..<5 { trs.append(batchReduce()) }
  let mr = trs.sorted()[2]
  let savedCount = Int(countp[0])
  _ = savedCount
  print(String(format: "BATCH_REDUCE us=%.1f", mr * 1e6))
  // Batched pipeline8 vs baseline (no host scanning gaps; 10 tokens per batch, ABAB).
  var bp: [Double] = [], bb: [Double] = []
  func batchPipe() -> Double {
    let reps = 10
    let cmd = q.makeCommandBuffer()!
    for _ in 0..<reps {
      let e1 = cmd.makeComputeCommandEncoder()!
      encScreen8(e1, 0); e1.endEncoding()
      let e2 = cmd.makeComputeCommandEncoder()!
      encReduce(e2); e2.endEncoding()
      let e3 = cmd.makeComputeCommandEncoder()!
      encGatherIndirect(e3, 0); e3.endEncoding()
    }
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) / Double(reps)
  }
  func batchBase() -> Double {
    let reps = 10
    let cmd = q.makeCommandBuffer()!
    for _ in 0..<reps {
      let e = cmd.makeComputeCommandEncoder()!
      encBase(e, 0); e.endEncoding()
    }
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) / Double(reps)
  }
  _ = batchPipe(); _ = batchBase()
  for _ in 0..<5 {
    bp.append(batchPipe()); bb.append(batchBase())
    bb.append(batchBase()); bp.append(batchPipe())
  }
  let mpb = bp.sorted()[bp.count / 2], mbb = bb.sorted()[bb.count / 2]
  print(String(format: "BATCH_PIPE8 vs BASE pipeline_us=%.0f baseline_us=%.0f speedup=%.2fx (count0=%d expected=%d)",
               mpb * 1e6, mbb * 1e6, mbb / mpb, Int(countp[0]), counts8[0]))
  // Batched fast-packed pipeline (screen5f -> reduce -> indirect gather) vs baseline.
  var bpf: [Double] = []
  func batchPipe5f() -> Double {
    let reps = 10
    let cmd = q.makeCommandBuffer()!
    for _ in 0..<reps {
      let e1 = cmd.makeComputeCommandEncoder()!
      encScreen5f(e1, 0); e1.endEncoding()
      let e2 = cmd.makeComputeCommandEncoder()!
      encReduce(e2); e2.endEncoding()
      let e3 = cmd.makeComputeCommandEncoder()!
      encGatherIndirect(e3, 0); e3.endEncoding()
    }
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    return (CFAbsoluteTimeGetCurrent() - t0) / Double(reps)
  }
  _ = batchPipe5f()
  for _ in 0..<5 {
    bpf.append(batchPipe5f()); bb.append(batchBase())
    bb.append(batchBase()); bpf.append(batchPipe5f())
  }
  let mpf = bpf.sorted()[bpf.count / 2]
  let mbb2 = bb.sorted()[bb.count / 2]
  print(String(format: "BATCH_PIPE5F vs BASE pipeline_us=%.0f baseline_us=%.0f speedup=%.2fx (count0=%d expected=%d)",
               mpf * 1e6, mbb2 * 1e6, mbb2 / mpf, Int(countp[0]), countsF[0]))
  // diagnostics: single screen8 commands vs batched
  var singleG: [Double] = [], singleW: [Double] = []
  for t in 0..<min(T, 32) {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encScreen8(e, t); e.endEncoding()
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    singleW.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
    singleG.append((cmd.gpuEndTime - cmd.gpuStartTime) * 1e6)
  }
  singleG.sort(); singleW.sort()
  print(String(format: "DIAG_SINGLE_SCREEN8 gpu_med_us=%.0f wall_med_us=%.0f", singleG[singleG.count / 2], singleW[singleW.count / 2]))
  // one command buffer per rep, sequential waits
  var seqW: [Double] = []
  for _ in 0..<8 {
    let cmd = q.makeCommandBuffer()!
    let e = cmd.makeComputeCommandEncoder()!
    encScreen8(e, 0); e.endEncoding()
    let t0 = CFAbsoluteTimeGetCurrent()
    cmd.commit(); cmd.waitUntilCompleted()
    seqW.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
  }
  seqW.sort()
  print(String(format: "DIAG_SEQ_CMDBUF_SCREEN8 med_us=%.0f", seqW[seqW.count / 2]))
}
