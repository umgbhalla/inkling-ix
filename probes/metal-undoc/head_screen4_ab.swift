import Foundation
import Metal
setbuf(stdout, nil)
let oldLibPath = CommandLine.arguments[1], newLibPath = CommandLine.arguments[2]
let dev = MTLCreateSystemDefaultDevice()!
func pipe(_ p: String, _ name: String) -> MTLComputePipelineState {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: p))
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: name)!)
}
let pOld = pipe(oldLibPath, "head_screen5f"), pNew = pipe(newLibPath, "head_screen5f4")
let q = dev.makeCommandQueue()!
let rows = 200058, nb = 72
func buf(_ n: Int, _ fill: UInt8 = 0) -> MTLBuffer {
  let b = dev.makeBuffer(length: n, options: .storageModeShared)!
  memset(b.contents(), Int32(fill), n)
  return b
}
let codes = buf(rows * nb * 20, 0x5a)
let scales = dev.makeBuffer(length: rows * nb * 2, options: .storageModeShared)!
let sp = scales.contents().bindMemory(to: UInt16.self, capacity: rows * nb)
for i in 0..<(rows * nb) { sp[i] = 0x3c00 }  // half 1.0
let err = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let ep = err.contents().bindMemory(to: Float.self, capacity: rows)
for i in 0..<rows { ep[i] = 1.0 }
let y = dev.makeBuffer(length: 2304 * 4, options: .storageModeShared)!
let yp = y.contents().bindMemory(to: Float.self, capacity: 2304)
for i in 0..<2304 { yp[i] = Float((i % 7) - 3) * 0.01 }
let hn = dev.makeBuffer(length: 4, options: .storageModeShared)!
hn.contents().bindMemory(to: Float.self, capacity: 1)[0] = 1.0
let low = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
let high = dev.makeBuffer(length: rows * 4, options: .storageModeShared)!
struct Args { var rows: UInt32; var nb: UInt32 }
var args = Args(rows: UInt32(rows), nb: UInt32(nb))
func makeCmd(_ p: MTLComputePipelineState, four: Bool) -> MTLCommandBuffer {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(p)
  e.setBuffer(codes, offset: 0, index: 0); e.setBuffer(scales, offset: 0, index: 1)
  e.setBuffer(err, offset: 0, index: 2); e.setBuffer(y, offset: 0, index: 3)
  e.setBuffer(hn, offset: 0, index: 4); e.setBuffer(low, offset: 0, index: 5)
  e.setBuffer(high, offset: 0, index: 6)
  e.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 7)
  if four { e.dispatchThreadgroups(MTLSize(width: (rows + 3) / 4, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)) }
  else { e.dispatchThreadgroups(MTLSize(width: rows, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)) }
  e.endEncoding()
  return cb
}
func run(_ p: MTLComputePipelineState, four: Bool) -> Double {
  let cb = makeCmd(p, four: four); let t0 = CFAbsoluteTimeGetCurrent()
  cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) * 1e6
}
func hashOut() -> UInt64 {
  var acc: UInt64 = 1469598103934665603
  for b in [low, high] {
    let p = b.contents().bindMemory(to: UInt8.self, capacity: rows * 4)
    for i in 0..<(rows * 4) { acc = (acc ^ UInt64(p[i])) &* 1099511628211 }
  }
  return acc
}
_ = run(pOld, four: false); let hOld = hashOut(); _ = run(pNew, four: true); let hNew = hashOut()
print("HASH_EQUAL \(hOld == hNew) \(hOld) \(hNew)")
var a: [Double] = [], b: [Double] = []
for _ in 0..<8 { a.append(run(pOld, four: false)); b.append(run(pNew, four: true)); b.append(run(pNew, four: true)); a.append(run(pOld, four: false)) }
let ma = a.sorted()[a.count/2], mb = b.sorted()[b.count/2]
print(String(format: "HEAD_SCREEN4_AB old_us=%.1f new_us=%.1f speedup=%.3fx", ma, mb, ma/mb))
