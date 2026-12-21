import Foundation
import Metal
setbuf(stdout, nil)
// Read bandwidth from shared vs private MTLBuffer. Usage: storage_probe <MB> <passes>
let MB = CommandLine.arguments.count > 1 ? Int(CommandLine.arguments[1])! : 512
let passes = CommandLine.arguments.count > 2 ? Int(CommandLine.arguments[2])! : 20
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_read(device const float4* in [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
  float4 acc = float4(0.0f);
  for (uint i = gid; i < n4; i += total) acc += in[i];
  out[gid] = acc.x + acc.y + acc.z + acc.w;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_read")!)
let sz = MB * 1024 * 1024
let n4 = UInt32(sz/16)
let outb = dev.makeBuffer(length: 2048*256*4, options: .storageModeShared)!
func bench(_ buf: MTLBuffer, label: String) {
  func run(_ reps: Int) -> Double {
    let cb = q.makeCommandBuffer()!
    for _ in 0..<reps {
      let e = cb.makeComputeCommandEncoder()!
      e.setComputePipelineState(pipe); e.setBuffer(buf, offset:0, index:0); e.setBuffer(outb, offset:0, index:1)
      var n = n4; e.setBytes(&n, length: 4, index: 2)
      e.dispatchThreadgroups(MTLSize(width: 2048, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 256, height:1, depth:1))
      e.endEncoding()
    }
    cb.commit(); cb.waitUntilCompleted()
    return cb.gpuEndTime - cb.gpuStartTime
  }
  _ = run(1)
  var ts: [Double] = []
  for _ in 0..<5 { ts.append(run(passes)) }
  let med = ts.sorted()[2]
  print(String(format: "STORAGE %@ MB=%d passes=%d ms=%.3f GBps=%.1f", label, MB, passes, med*1000, Double(sz)*Double(passes)/med/1e9))
}
let shared = dev.makeBuffer(length: sz, options: .storageModeShared)!
memset(shared.contents(), 1, sz)
bench(shared, label: "shared")
let priv = dev.makeBuffer(length: sz, options: .storageModePrivate)!
let cb = q.makeCommandBuffer()!; let blit = cb.makeBlitCommandEncoder()!; blit.copy(from: shared, sourceOffset: 0, to: priv, destinationOffset: 0, size: sz); blit.endEncoding(); cb.commit(); cb.waitUntilCompleted()
bench(priv, label: "private")
