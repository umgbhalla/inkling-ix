// Engine-style validation harness for engine/kernels/head_screen.metal:
// single concurrent compute encoder per token + explicit buffer barriers (same pattern as Engine.swift).
// Usage: head_screen_engine_probe lib.metallib table_dir model h.bin out_tokens.bin [out_counts.bin] [out_fallback.bin]
import Foundation
import Metal
setbuf(stdout, nil)

let a = CommandLine.arguments
guard a.count >= 7 else { print("usage: probe lib table_dir model h.bin out_tokens [out_counts] [out_fallback]"); exit(2) }
let libPath = a[1], tableDir = a[2], modelPath = a[3], hPath = a[4], outTokens = a[5]
let outCounts = a.count > 6 ? a[6] : ""
let outFallback = a.count > 7 ? a[7] : ""
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func pipe(_ n: String) -> MTLComputePipelineState {
  guard let f = lib.makeFunction(name: n) else { print("NO_FN \(n)"); exit(2) }
  return try! dev.makeComputePipelineState(function: f)
}
let pHnorm = pipe("head_hnorm"), pScreen = pipe("head_screen5f")
let pReduceMax = pipe("head_reduce_max"), pCompact = pipe("head_compact")
let pGather = pipe("head_gather"), pFallback = pipe("head_full_fallback"), pPick = pipe("head_pick")
let q = dev.makeCommandQueue()!
let metaData = try! Data(contentsOf: URL(fileURLWithPath: tableDir + "/meta.json"))
let meta = try! JSONSerialization.jsonObject(with: metaData) as! [String: Any]
let D = meta["D"] as! Int, rows = meta["rows"] as! Int, nb = meta["nb"] as! Int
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
  fh.seek(toFileOffset: UInt64(8 + Int(hdrLen) + offs[0]))
  let bytes = rows * D * 2
  let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
  var done = 0
  while done < bytes {
    let n = min(64 << 20, bytes - done)
    let d = fh.readData(ofLength: n); precondition(d.count == n)
    d.withUnsafeBytes { memcpy(b.contents().advanced(by: done), $0.baseAddress!, n) }
    done += n
  }
  try? fh.close(); return b
}()
let hnb = dev.makeBuffer(length: 4, options: .storageModeShared)!
let ctrlb = dev.makeBuffer(length: 20, options: .storageModeShared)!
let fargsb = dev.makeBuffer(length: 12, options: .storageModeShared)!
let lowb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let highb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let partialb = dev.makeBuffer(length: 128 * 4, options: .storageModeShared)!
let idsb = dev.makeBuffer(length: cap * 4, options: .storageModeShared)!
let candb = dev.makeBuffer(length: cap * 4, options: .storageModeShared)!
let logitsb = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let tokenb = dev.makeBuffer(length: 4, options: .storageModeShared)!
let genb = dev.makeBuffer(length: 4, options: .storageModeShared)!
let ctrlp = ctrlb.contents().bindMemory(to: UInt32.self, capacity: 5)
ctrlp[1] = 1; ctrlp[2] = 1
let fargsp = fargsb.contents().bindMemory(to: UInt32.self, capacity: 3)
fargsp[1] = 1; fargsp[2] = 1
let tokenp = tokenb.contents().bindMemory(to: UInt32.self, capacity: 1)

struct ScreenArgs { var rows: UInt32; var nb: UInt32 }
struct ReduceArgs { var rows: UInt32 }
struct CompactArgs { var rows: UInt32; var cap: UInt32; var ng: UInt32 }
struct GatherArgs { var cols: UInt32 }
struct FallbackArgs { var cols: UInt32; var cap: UInt32 }
struct PickArgs { var rows: UInt32; var cap: UInt32 }

func setArgs<A>(_ e: MTLComputeCommandEncoder, _ v: A, _ index: Int) {
  var x = v
  withUnsafeBytes(of: &x) { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
}
var tokens = [UInt32](repeating: 0, count: T)
var counts = [UInt32](repeating: 0, count: T)
var fallbacks = [UInt8](repeating: 0, count: T)
var fbCount = 0
var totalGpu = 0.0, totalWall = 0.0
let tAll0 = CFAbsoluteTimeGetCurrent()
for t in 0..<T {
  let cmd = q.makeCommandBuffer()!
  let e = cmd.makeComputeCommandEncoder(dispatchType: .concurrent)!
  // 1. GPU-only outward hnorm
  e.setComputePipelineState(pHnorm)
  e.setBuffer(hb, offset: t * D * 4, index: 0)
  e.setBuffer(hnb, offset: 0, index: 1)
  e.setBuffer(ctrlb, offset: 0, index: 2)
  e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 2. fast-packed 5f screen
  e.setComputePipelineState(pScreen)
  e.setBuffer(codesb, offset: 0, index: 0); e.setBuffer(scalesb, offset: 0, index: 1)
  e.setBuffer(errb, offset: 0, index: 2); e.setBuffer(hb, offset: t * D * 4, index: 3)
  e.setBuffer(hnb, offset: 0, index: 4); e.setBuffer(lowb, offset: 0, index: 5); e.setBuffer(highb, offset: 0, index: 6)
  setArgs(e, ScreenArgs(rows: UInt32(rows), nb: UInt32(nb)), 7)
  e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 3. parallel max
  e.setComputePipelineState(pReduceMax)
  e.setBuffer(lowb, offset: 0, index: 0); e.setBuffer(partialb, offset: 0, index: 1); e.setBuffer(ctrlb, offset: 0, index: 2)
  e.setBuffer(fargsb, offset: 0, index: 3)
  setArgs(e, ReduceArgs(rows: UInt32(rows)), 4)
  e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 4. compact survivors
  e.setComputePipelineState(pCompact)
  e.setBuffer(highb, offset: 0, index: 0); e.setBuffer(partialb, offset: 0, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2); e.setBuffer(ctrlb, offset: 0, index: 3); e.setBuffer(lowb, offset: 0, index: 4)
  e.setBuffer(fargsb, offset: 0, index: 5)
  setArgs(e, CompactArgs(rows: UInt32(rows), cap: UInt32(cap), ng: 128), 6)
  e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 5. indirect gather (32 threads, same reduction order as engine gemv)
  e.setComputePipelineState(pGather)
  e.setBuffer(rawb, offset: 0, index: 0); e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(idsb, offset: 0, index: 2); e.setBuffer(ctrlb, offset: 0, index: 3); e.setBuffer(candb, offset: 0, index: 4)
  setArgs(e, GatherArgs(cols: UInt32(D)), 5)
  e.dispatchThreadgroups(indirectBuffer: ctrlb, indirectBufferOffset: 0, threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 6. guarded full-head fallback
  e.setComputePipelineState(pFallback)
  e.setBuffer(rawb, offset: 0, index: 0); e.setBuffer(hb, offset: t * D * 4, index: 1)
  e.setBuffer(logitsb, offset: 0, index: 2); e.setBuffer(ctrlb, offset: 0, index: 3)
  setArgs(e, FallbackArgs(cols: UInt32(D), cap: UInt32(cap)), 4)
  e.dispatchThreadgroups(indirectBuffer: fargsb, indirectBufferOffset: 0, threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.memoryBarrier(scope: .buffers)
  // 7. pick token (candidate or full fallback)
  e.setComputePipelineState(pPick)
  e.setBuffer(candb, offset: 0, index: 0); e.setBuffer(idsb, offset: 0, index: 1)
  e.setBuffer(logitsb, offset: 0, index: 2); e.setBuffer(ctrlb, offset: 0, index: 3)
  e.setBuffer(tokenb, offset: 0, index: 4); e.setBuffer(genb, offset: 0, index: 5)
  setArgs(e, PickArgs(rows: UInt32(rows), cap: UInt32(cap)), 6)
  e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
  e.endEncoding()
  let t0 = CFAbsoluteTimeGetCurrent()
  cmd.commit(); cmd.waitUntilCompleted()
  totalWall += CFAbsoluteTimeGetCurrent() - t0
  totalGpu += cmd.gpuEndTime - cmd.gpuStartTime
  let n = Int(ctrlp[0])
  let fb = ctrlp[3] != 0 || ctrlp[4] != 0 || n == 0 || n > cap
  tokens[t] = tokenp[0]
  counts[t] = UInt32(n)
  if fb { fallbacks[t] = 1; fbCount += 1 }
}
let total = CFAbsoluteTimeGetCurrent() - tAll0
tokens.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: outTokens)) }
if !outCounts.isEmpty { counts.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: outCounts)) } }
if !outFallback.isEmpty { fallbacks.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: outFallback)) } }
print(String(format: "ENGINE_STYLE positions=%d fallback=%d gpu_us=%.1f wall_us=%.1f total_ms=%.1f",
             T, fbCount, totalGpu / Double(T) * 1e6, totalWall / Double(T) * 1e6, total * 1000))
