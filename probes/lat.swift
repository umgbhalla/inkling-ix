import Foundation
import Metal
import Darwin
setbuf(stdout, nil)

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_empty(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  if (gid == 999999999u) out[0] = gid;
}
kernel void k_spin(device volatile uint* flag [[buffer(0)]], device volatile uint* ack [[buffer(1)]], constant uint& n [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  for (uint r = 1; r <= n; ++r) {
    uint spin = 0;
    while (flag[0] < r && spin < 500000000u) { spin++; }
    if (flag[0] < r) {
      if (gid == 0) ack[0] = 0xdeadbeefu;
      return;
    }
    if (gid == 0) ack[0] = r;
  }
}
"""
let dev = MTLCreateSystemDefaultDevice()!
let lopts = MTLCompileOptions(); lopts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: lopts)
let q = dev.makeCommandQueue()!
let emptyPipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_empty")!)
let spinPipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_spin")!)
let dummy = dev.makeBuffer(length: 64, options: .storageModeShared)!

func measureEmpty(groups: Int, tpg: Int, reps: Int) -> (gpu: Double, wall: Double) {
  let cb = q.makeCommandBuffer()!
  let t0 = CFAbsoluteTimeGetCurrent()
  for _ in 0..<reps {
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(emptyPipe)
    e.setBuffer(dummy, offset: 0, index: 0)
    e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tpg, height: 1, depth: 1))
    e.endEncoding()
  }
  cb.commit(); cb.waitUntilCompleted()
  let t1 = CFAbsoluteTimeGetCurrent()
  return (cb.gpuEndTime - cb.gpuStartTime, t1 - t0)
}

for (g, t) in [(1,32),(1,256),(64,256),(2048,256)] {
  let reps = 2000
  _ = measureEmpty(groups: g, tpg: t, reps: 10)
  var gs: [Double] = [], ws: [Double] = []
  for _ in 0..<5 {
    let r = measureEmpty(groups: g, tpg: t, reps: reps)
    gs.append(r.gpu / Double(reps) * 1e6); ws.append(r.wall / Double(reps) * 1e6)
  }
  print(String(format: "empty_dispatch groups=%d tpg=%d gpu_us=%.2f wall_us=%.2f", g, t, gs.sorted()[2], ws.sorted()[2]))
}

var commitLat: [Double] = []
for _ in 0..<2000 {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(emptyPipe)
  e.setBuffer(dummy, offset: 0, index: 0)
  e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
  e.endEncoding()
  let t0 = CFAbsoluteTimeGetCurrent()
  cb.commit(); cb.waitUntilCompleted()
  commitLat.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
}
commitLat.sort()
print(String(format: "commit_complete_wall_us p50=%.2f p90=%.2f p99=%.2f", commitLat[1000], commitLat[1800], commitLat[1980]))

func measureBarrier(barriersPerCB: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(emptyPipe)
  e.setBuffer(dummy, offset: 0, index: 0)
  for _ in 0..<barriersPerCB {
    e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
  }
  e.endEncoding()
  cb.commit(); cb.waitUntilCompleted()
  return (cb.gpuEndTime - cb.gpuStartTime) / Double(barriersPerCB) * 1e6
}
_ = measureBarrier(barriersPerCB: 10)
var bs: [Double] = []
for _ in 0..<5 { bs.append(measureBarrier(barriersPerCB: 2000)) }
print(String(format: "dispatch_plus_barrier_us=%.2f", bs.sorted()[2]))

// CPU <-> GPU shared memory ping-pong, persistent kernel
let flag = dev.makeBuffer(length: 4, options: .storageModeShared)!
let ack = dev.makeBuffer(length: 4, options: .storageModeShared)!
let N = 200
let rounds = UInt32(N)
let f = flag.contents().bindMemory(to: UInt32.self, capacity: 1)
let a = ack.contents().bindMemory(to: UInt32.self, capacity: 1)
f[0] = 0; a[0] = 0
var ncopy = rounds
let cb = q.makeCommandBuffer()!
let e = cb.makeComputeCommandEncoder()!
e.setComputePipelineState(spinPipe)
e.setBuffer(flag, offset: 0, index: 0)
e.setBuffer(ack, offset: 0, index: 1)
e.setBytes(&ncopy, length: 4, index: 2)
e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
e.endEncoding()
cb.commit()
usleep(10000)
var rt: [Double] = []
var timedOut = false
for r in 1...N {
  let t0 = CFAbsoluteTimeGetCurrent()
  f[0] = UInt32(r)
  let deadline = CFAbsoluteTimeGetCurrent() + 2.0
  while a[0] < UInt32(r) && a[0] != 0xdeadbeef && CFAbsoluteTimeGetCurrent() < deadline { }
  if a[0] == 0xdeadbeef || a[0] < UInt32(r) { timedOut = true; print("spin timeout at round \(r) ack=\(a[0])"); break }
  rt.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
  usleep(100)
}
if timedOut { cb.waitUntilCompleted() }
else { cb.waitUntilCompleted() }
if rt.count > 10 {
  rt.sort()
  print(String(format: "shared_signal_roundtrip_us p50=%.2f p90=%.2f p99=%.2f n=%d", rt[rt.count/2], rt[rt.count*9/10], rt[rt.count*99/100], rt.count))
}
