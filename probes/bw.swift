import Foundation
import Metal

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_read(device const float4* in [[buffer(0)]], device float* out [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
  float4 acc = float4(0.0f);
  for (uint i = gid; i < n4; i += total) {
    acc += in[i];
  }
  out[gid] = acc.x + acc.y + acc.z + acc.w;
}
kernel void k_write(device float4* out [[buffer(0)]], constant uint& n4 [[buffer(1)]], uint gid [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
  float4 v = float4(1.0f, 2.0f, 3.0f, 4.0f);
  for (uint i = gid; i < n4; i += total) {
    out[i] = v;
  }
}
kernel void k_copy(device const float4* in [[buffer(0)]], device float4* out [[buffer(1)]], constant uint& n4 [[buffer(2)]], uint gid [[thread_position_in_grid]], uint total [[threads_per_grid]]) {
  for (uint i = gid; i < n4; i += total) {
    out[i] = in[i];
  }
}
"""
let dev = MTLCreateSystemDefaultDevice()!
let opts = MTLCompileOptions()
let lib = try! dev.makeLibrary(source: src, options: opts)
let q = dev.makeCommandQueue()!
let rPipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_read")!)
let wPipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_write")!)
let cPipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_copy")!)

let threadsPerGroup = 256
let groups = 2048
let threads = threadsPerGroup * groups
let scratch = dev.makeBuffer(length: threads * 4, options: .storageModeShared)!

func run(_ pipe: MTLComputePipelineState, _ bufs: [MTLBuffer], _ n4: UInt32, reps: Int) -> Double {
  var n4v = n4
  let cb = q.makeCommandBuffer()!
  for _ in 0..<reps {
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    for (i, b) in bufs.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.setBytes(&n4v, length: 4, index: bufs.count)
    enc.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: threadsPerGroup, height: 1, depth: 1))
    enc.endEncoding()
  }
  cb.commit()
  cb.waitUntilCompleted()
  return cb.gpuEndTime - cb.gpuStartTime
}

let mb: UInt64 = 1024*1024
let sizes: [UInt64] = [64*1024, 256*1024, 1*mb, 4*mb, 16*mb, 48*mb, 64*mb, 128*mb, 256*mb, 512*mb, 1*1024*mb, 2*1024*mb, 4*1024*mb, 8*1024*mb, 12*1024*mb, 16*1024*mb]
print("mode,size_bytes,reps,ms,GBps")
for sz in sizes {
  let n4 = UInt32(sz / 16)
  guard let a = dev.makeBuffer(length: Int(sz), options: .storageModeShared) else { print("alloc_fail \(sz)"); continue }
  memset(a.contents(), 1, Int(sz))
  // choose reps so each test runs >= ~5ms if possible
  var reps = 1
  if sz <= 1*mb { reps = 2000 } else if sz <= 16*mb { reps = 200 } else if sz <= 128*mb { reps = 20 } else if sz <= 512*mb { reps = 8 } else { reps = 5 }
  // warmup
  _ = run(rPipe, [a, scratch], n4, reps: 2)
  _ = run(wPipe, [a], n4, reps: 2)
  var rt: [Double] = [], wt: [Double] = []
  for _ in 0..<5 { rt.append(run(rPipe, [a, scratch], n4, reps: reps)) }
  for _ in 0..<5 { wt.append(run(wPipe, [a], n4, reps: reps)) }
  let rmed = rt.sorted()[2], wmed = wt.sorted()[2]
  print(String(format: "read,%llu,%d,%.3f,%.1f", sz, reps, rmed*1000, Double(sz*UInt64(reps))/rmed/1e9))
  print(String(format: "write,%llu,%d,%.3f,%.1f", sz, reps, wmed*1000, Double(sz*UInt64(reps))/wmed/1e9))
  if sz <= 8*1024*mb {
    guard let b = dev.makeBuffer(length: Int(sz), options: .storageModeShared) else { print("copy_alloc_fail \(sz)"); continue }
    _ = run(cPipe, [a, b], n4, reps: 2)
    var ct: [Double] = []
    for _ in 0..<5 { ct.append(run(cPipe, [a, b], n4, reps: reps)) }
    let cmed = ct.sorted()[2]
    print(String(format: "copy,%llu,%d,%.3f,%.1f", sz, reps, cmed*1000, 2.0*Double(sz*UInt64(reps))/cmed/1e9))
  }
}
