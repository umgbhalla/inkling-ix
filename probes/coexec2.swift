import Foundation
import Metal
import Darwin
setbuf(stdout, nil)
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
let sz = 1024*1024*1024
let n4 = UInt32(sz/16)
let a = dev.makeBuffer(length: sz, options: .storageModeShared)!
memset(a.contents(), 1, sz)
let scratch = dev.makeBuffer(length: 2048*256*4, options: .storageModeShared)!
func gpuRead(_ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  for _ in 0..<reps {
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipe); e.setBuffer(a, offset:0, index:0); e.setBuffer(scratch, offset:0, index:1)
    var n = n4; e.setBytes(&n, length: 4, index: 2)
    e.dispatchThreadgroups(MTLSize(width: 2048, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 256, height:1, depth:1))
    e.endEncoding()
  }
  cb.commit(); cb.waitUntilCompleted()
  return cb.gpuEndTime - cb.gpuStartTime
}
_ = gpuRead(2)
var base: [Double] = []
for _ in 0..<5 { base.append(gpuRead(5)) }
let bmed = base.sorted()[2]
print(String(format: "gpu_only GBps=%.1f", Double(sz*5)/bmed/1e9))
// CPU memory streaming load: 12 threads read/write 1GB each in chunks
let stopFlag = UnsafeMutablePointer<Int32>.allocate(capacity: 1); stopFlag.pointee = 0
let cpuSz = 512*1024*1024
let cpuBuf = UnsafeMutablePointer<Float>.allocate(capacity: cpuSz/4)
for i in 0..<(cpuSz/4) { cpuBuf[i] = Float(i % 100) }
var ts: [Thread] = []
for t in 0..<12 {
  let th = Thread {
    let n = cpuSz/4
    var sum: Float = 0
    while stopFlag.pointee == 0 {
      var i = (t * 4096) % n
      for _ in 0..<1000000 {
        sum += cpuBuf[i]
        i = (i + 4096) % n
      }
    }
    _ = sum
  }
  th.start(); ts.append(th)
}
usleep(300000)
var loaded: [Double] = []
for _ in 0..<5 { loaded.append(gpuRead(5)) }
let lmed = loaded.sorted()[2]
stopFlag.pointee = 1
print(String(format: "gpu_with_12cpu_memload GBps=%.1f slowdown=%.2f%%", Double(sz*5)/lmed/1e9, (lmed/bmed-1)*100))
