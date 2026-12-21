import Foundation
import Metal
setbuf(stdout, nil)

let libPath = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ name: String) -> MTLComputePipelineState {
  guard let fn = lib.makeFunction(name: name) else { print("NO_FN \(name)"); exit(2) }
  return try! dev.makeComputePipelineState(function: fn)
}
let pRaw = pipe("gemv_raw_bf16")
let pCode = pipe("gemv_code_bf16")
let pUnpack = pipe("unpack_bf16")
let q = dev.makeCommandQueue()!

func bitWidth(_ v: Int) -> Int {
  var x = v, w = 0
  while x > 0 { w += 1; x >>= 1 }
  return w
}

// Deterministic bf16 weight generator with block-varying exponent spans (w 0..4).
@inline(__always) func genWeight(_ i: Int) -> UInt16 {
  let blk = i >> 6
  let h0 = UInt32(truncatingIfNeeded: blk &* 2654435761) ^ 0x9e3779b9
  let spanSel = Int((h0 >> 24) & 7) * 2 + 1          // 1..15
  let baseExp = 118 + Int((h0 >> 16) & 15)           // 118..133
  let h = UInt32(truncatingIfNeeded: i &* 2654435761) ^ 0x85ebca6b
  let delta = Int((h >> 8) % UInt32(spanSel + 1))
  let eng = baseExp - delta
  let sign = (h >> 31) & 1
  let mant = h & 0x7f
  return UInt16((sign << 15) | (UInt32(eng) << 7) | mant)
}

// Pack arbitrary bit patterns (already in bf16 buffer) with same layout.
func packBits(_ bits: [UInt16], nb: Int, totalBlocks: Int) -> (MTLBuffer, MTLBuffer, Int) {
  let ngroups = (totalBlocks + 65535) / 65536
  let maxPerBlock = 132
  let data = dev.makeBuffer(length: totalBlocks * maxPerBlock + 16, options: .storageModeShared)!
  let bases = dev.makeBuffer(length: ngroups * 8, options: .storageModeShared)!
  let dp = data.contents().bindMemory(to: UInt8.self, capacity: totalBlocks * maxPerBlock + 16)
  let bp = bases.contents().bindMemory(to: UInt64.self, capacity: ngroups)
  var cursor = 0
  let tmp = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536 * maxPerBlock)
  defer { tmp.deallocate() }
  for g in 0..<ngroups {
    let gn = min(65536, totalBlocks - g * 65536)
    let gbase = cursor
    bp[g] = UInt64(gbase)
    var pcur = 0
    for local in 0..<gn {
      let block = g * 65536 + local
      var top = 0, minExp = 255
      for j in 0..<64 {
        let b = Int(bits[block * 64 + j])
        let e = (b >> 7) & 0xff
        if e > top { top = e }
        if e < minExp { minExp = e }
      }
      let w = bitWidth(top - minExp)
      let offBytes = pcur
      let desc = UInt32(top) | (UInt32(w) << 8) | (UInt32(offBytes / 8) << 12)
      let dptr = UnsafeMutableRawPointer(dp + gbase + local * 4).assumingMemoryBound(to: UInt32.self)
      dptr.pointee = desc
      pcur += 64 + 8 * w
    }
    // second pass: payload now that offsets are known (recompute from bits)
    var pc = 0
    for local in 0..<gn {
      let block = g * 65536 + local
      var top = 0, minExp = 255
      for j in 0..<64 {
        let b = Int(bits[block * 64 + j])
        let e = (b >> 7) & 0xff
        if e > top { top = e }
        if e < minExp { minExp = e }
      }
      let w = bitWidth(top - minExp)
      for j in 0..<(64 + 8 * w) { tmp[pc + j] = 0 }
      for j in 0..<64 {
        let b = Int(bits[block * 64 + j])
        let e = (b >> 7) & 0xff
        let sm = UInt8((b >> 8) & 0x80) | UInt8(b & 0x7f)
        tmp[pc + j] = sm
        if w > 0 {
          let delta = top - e
          let bitpos = j * w
          let byte = bitpos >> 3
          let sh = bitpos & 7
          let v = delta << sh
          tmp[pc + 64 + byte] |= UInt8(v & 0xff)
          if sh + w > 8 { tmp[pc + 64 + byte + 1] |= UInt8((v >> 8) & 0xff) }
        }
      }
      pc += 64 + 8 * w
    }
    memcpy(dp + gbase + gn * 4, tmp, pc)
    cursor = gbase + gn * 4 + pc
  }
  return (data, bases, cursor)
}

// Allocates raw weights, packs code layout, returns buffers + packed byte count.
func makeTensor(N: Int, K: Int) -> (MTLBuffer, MTLBuffer, MTLBuffer, MTLBuffer, Int, Int) {
  let nb = K / 64
  let totalBlocks = N * nb
  let ngroups = (totalBlocks + 65535) / 65536
  let raw = dev.makeBuffer(length: N * K * 2, options: .storageModeShared)!
  let rp = raw.contents().bindMemory(to: UInt16.self, capacity: N * K)
  let data = dev.makeBuffer(length: totalBlocks * 132 + 16, options: .storageModeShared)!
  let bases = dev.makeBuffer(length: ngroups * 8, options: .storageModeShared)!
  let dp = data.contents().bindMemory(to: UInt8.self, capacity: totalBlocks * 132 + 16)
  let bp = bases.contents().bindMemory(to: UInt64.self, capacity: ngroups)
  let tmp = UnsafeMutablePointer<UInt8>.allocate(capacity: 65536 * 132)
  defer { tmp.deallocate() }
  let weights = UnsafeMutablePointer<UInt16>.allocate(capacity: 64)
  defer { weights.deallocate() }
  var cursor = 0
  for g in 0..<ngroups {
    let gn = min(65536, totalBlocks - g * 65536)
    let gbase = cursor
    bp[g] = UInt64(gbase)
    var pcur = 0
    for local in 0..<gn {
      let block = g * 65536 + local
      let row = block / nb
      let kb = block % nb
      let start = row * K + kb * 64
      for j in 0..<64 {
        let v = genWeight(row * K + kb * 64 + j)
        rp[start + j] = v
        weights[j] = v
      }
      var top = 0, minExp = 255
      for j in 0..<64 {
        let e = Int(weights[j] >> 7) & 0xff
        if e > top { top = e }
        if e < minExp { minExp = e }
      }
      let w = bitWidth(top - minExp)
      let desc = UInt32(top) | (UInt32(w) << 8) | (UInt32(pcur / 8) << 12)
      let dptr = UnsafeMutableRawPointer(dp + gbase + local * 4).assumingMemoryBound(to: UInt32.self)
      dptr.pointee = desc
      for j in 0..<(64 + 8 * w) { tmp[pcur + j] = 0 }
      for j in 0..<64 {
        let b = Int(weights[j])
        let e = (b >> 7) & 0xff
        let sm = UInt8((b >> 8) & 0x80) | UInt8(b & 0x7f)
        tmp[pcur + j] = sm
        if w > 0 {
          let delta = top - e
          let bitpos = j * w
          let byte = bitpos >> 3
          let sh = bitpos & 7
          let v = delta << sh
          tmp[pcur + 64 + byte] |= UInt8(v & 0xff)
          if sh + w > 8 { tmp[pcur + 64 + byte + 1] |= UInt8((v >> 8) & 0xff) }
        }
      }
      pcur += 64 + 8 * w
    }
    memcpy(dp + gbase + gn * 4, tmp, pcur)
    cursor = gbase + gn * 4 + pcur
  }
  return (raw, data, bases, raw, cursor, totalBlocks)
}

// 1) Exhaustive codec roundtrip over all 65536 bf16 patterns (NaN/-0 included).
// Blocks of 64 consecutive patterns: spans include 0..255, w up to 8.
do {
  let N = 1024, K = 64
  let totalBlocks = N * K / 64
  var bits = [UInt16](repeating: 0, count: N * K)
  for i in 0..<bits.count { bits[i] = UInt16(i & 0xffff) }
  let (data, bases, packed) = packBits(bits, nb: 1, totalBlocks: totalBlocks)
  let rawBuf = dev.makeBuffer(length: bits.count * 2, options: .storageModeShared)!
  let rp = rawBuf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
  for i in 0..<bits.count { rp[i] = bits[i] }
  let outBuf = dev.makeBuffer(length: bits.count * 2, options: .storageModeShared)!
  let out = outBuf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
  let cmd = q.makeCommandBuffer()!
  let enc = cmd.makeComputeCommandEncoder()!
  enc.setComputePipelineState(pUnpack)
  enc.setBuffer(data, offset: 0, index: 0); enc.setBuffer(bases, offset: 0, index: 1)
  enc.setBuffer(outBuf, offset: 0, index: 2)
  var tb = UInt32(totalBlocks)
  enc.setBytes(&tb, length: 4, index: 3)
  enc.dispatchThreadgroups(MTLSize(width: totalBlocks, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  var mism = 0; var firstBad = -1
  for i in 0..<bits.count where out[i] != rp[i] { mism += 1; if firstBad < 0 { firstBad = i } }
  print("CODEC_EXHAUSTIVE patterns=65536 blocks=\(totalBlocks) packed_bytes=\(packed) mismatches=\(mism) firstBad=\(firstBad)")
  if mism != 0 { exit(5) }
}

// 1b) Width-specific codec test: exercise w=0..8 explicitly (mixed delta spans).
do {
  let blocks = 9 * 16
  let N = blocks, K = 64
  var bits = [UInt16](repeating: 0, count: N * K)
  for bi in 0..<blocks {
    let w = bi % 9
    let top = 255
    let maxDelta = w == 0 ? 0 : ((1 << w) - 1)
    for j in 0..<64 {
      let delta = w == 0 ? 0 : (j * maxDelta) / 63
      let exp = top - delta
      let sign = UInt16((j & 1) << 15)
      let mant = UInt16((j * 37 + bi * 11) & 0x7f)
      bits[bi * 64 + j] = sign | UInt16(exp << 7) | mant
    }
  }
  let (data, bases, packed) = packBits(bits, nb: 1, totalBlocks: blocks)
  let rawBuf = dev.makeBuffer(length: bits.count * 2, options: .storageModeShared)!
  let rp = rawBuf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
  for i in 0..<bits.count { rp[i] = bits[i] }
  let outBuf = dev.makeBuffer(length: bits.count * 2, options: .storageModeShared)!
  let out = outBuf.contents().bindMemory(to: UInt16.self, capacity: bits.count)
  let cmd = q.makeCommandBuffer()!
  let enc = cmd.makeComputeCommandEncoder()!
  enc.setComputePipelineState(pUnpack)
  enc.setBuffer(data, offset: 0, index: 0); enc.setBuffer(bases, offset: 0, index: 1)
  enc.setBuffer(outBuf, offset: 0, index: 2)
  var tb = UInt32(blocks)
  enc.setBytes(&tb, length: 4, index: 3)
  enc.dispatchThreadgroups(MTLSize(width: blocks, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  enc.endEncoding(); cmd.commit(); cmd.waitUntilCompleted()
  var mism = 0
  for i in 0..<bits.count where out[i] != rp[i] { mism += 1 }
  print("CODEC_WIDTHS blocks=\(blocks) widths=0..8 packed_bytes=\(packed) mismatches=\(mism)")
  if mism != 0 { exit(6) }
}

// 2) GEMV raw vs block-code: bit-exact outputs and interleaved throughput.
let shapes: [(Int, Int, Int)] = [
  (2304, 2304, 40), (2304, 3072, 30), (3072, 2304, 30),
  (2304, 1152, 60), (1152, 2304, 60), (16384, 2304, 8),
]
for (N, K, reps) in shapes {
  let nb = K / 64
  let t0 = CFAbsoluteTimeGetCurrent()
  let (raw, data, bases, _, packed, totalBlocks) = makeTensor(N: N, K: K)
  let packTime = CFAbsoluteTimeGetCurrent() - t0
  let xbuf = dev.makeBuffer(length: K * 2, options: .storageModeShared)!
  let xp = xbuf.contents().bindMemory(to: UInt16.self, capacity: K)
  for k in 0..<K {
    let v = Float((k % 13) - 6) * 0.03125
    let bits = v.bitPattern
    xp[k] = UInt16((bits >> 16) & 0xffff)
  }
  let yRaw = dev.makeBuffer(length: N * 4, options: .storageModeShared)!
  let yCode = dev.makeBuffer(length: N * 4, options: .storageModeShared)!
  let yrp = yRaw.contents().bindMemory(to: Float.self, capacity: N)
  let ycp = yCode.contents().bindMemory(to: Float.self, capacity: N)
  func encRaw(_ e: MTLComputeCommandEncoder) {
    e.setComputePipelineState(pRaw)
    e.setBuffer(raw, offset: 0, index: 0); e.setBuffer(xbuf, offset: 0, index: 1)
    e.setBuffer(yRaw, offset: 0, index: 2)
    var kk = UInt32(K); e.setBytes(&kk, length: 4, index: 3)
    e.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
  func encCode(_ e: MTLComputeCommandEncoder) {
    e.setComputePipelineState(pCode)
    e.setBuffer(data, offset: 0, index: 0); e.setBuffer(bases, offset: 0, index: 1)
    e.setBuffer(xbuf, offset: 0, index: 2); e.setBuffer(yCode, offset: 0, index: 3)
    var nbb = UInt32(nb), tbb = UInt32(totalBlocks)
    e.setBytes(&nbb, length: 4, index: 4); e.setBytes(&tbb, length: 4, index: 5)
    e.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
  }
  // correctness: one dispatch each, compare bit patterns
  let ccmd = q.makeCommandBuffer()!
  let cenc = ccmd.makeComputeCommandEncoder()!
  encRaw(cenc); encCode(cenc); cenc.endEncoding(); ccmd.commit(); ccmd.waitUntilCompleted()
  var bitMism = 0; var maxAbsDiff: Float = 0
  for i in 0..<N {
    if yrp[i].bitPattern != ycp[i].bitPattern { bitMism += 1 }
    let d = abs(yrp[i] - ycp[i]); if d > maxAbsDiff { maxAbsDiff = d }
  }
  // warmup
  for _ in 0..<2 {
    let wc = q.makeCommandBuffer()!; let we = wc.makeComputeCommandEncoder()!
    encRaw(we); encCode(we); we.endEncoding(); wc.commit()
  }
  ccmd.waitUntilCompleted()
  var tr: [Double] = [], tc: [Double] = []
  for _ in 0..<5 {
    for which in 0..<2 {
      let cmd = q.makeCommandBuffer()!
      let enc = cmd.makeComputeCommandEncoder()!
      for _ in 0..<reps { if which == 0 { encRaw(enc) } else { encCode(enc) } }
      enc.endEncoding()
      let t = CFAbsoluteTimeGetCurrent()
      cmd.commit(); cmd.waitUntilCompleted()
      let dt = (CFAbsoluteTimeGetCurrent() - t) / Double(reps)
      if which == 0 { tr.append(dt) } else { tc.append(dt) }
    }
  }
  let mr = tr.sorted()[2], mc = tc.sorted()[2]
  let rawBytes = Double(N) * Double(K) * 2.0
  let codeBytes = Double(packed)
  let bwR = rawBytes / mr / 1e9
  let bwC = codeBytes / mc / 1e9
  print(String(format: "GEMV N=%d K=%d blocks=%d rawMB=%.1f codeMB=%.2f pack=%.2fs bitMism=%d maxAbsDiff=%.3g raw_us=%.1f code_us=%.1f time_ratio=%.3fx raw_GBs=%.1f code_GBs=%.1f bw_gain=%.2fx",
               N, K, totalBlocks, rawBytes / 1e6, codeBytes / 1e6, packTime, bitMism, maxAbsDiff,
               mr * 1e6, mc * 1e6, mc / mr, bwR, bwC, bwR / bwC))
}
