import Foundation
import Metal
import Darwin
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeCommandQueue()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid == 0) out[0] = 7; }
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let outb = dev.makeBuffer(length: 16, options: .storageModeShared)!
let ev = dev.makeSharedEvent()!
let N = 500
var lat: [Double] = []
for r in 1...N {
  let cb = q.makeCommandBuffer()!
  cb.encodeWaitForEvent(ev, value: UInt64(r))
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
  e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1))
  e.endEncoding()
  cb.encodeSignalEvent(ev, value: UInt64(r + 1000))
  let t0 = CFAbsoluteTimeGetCurrent()
  ev.signaledValue = UInt64(r)
  cb.commit()
  while ev.signaledValue < UInt64(r + 1000) { }
  lat.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
}
lat.sort()
print(String(format: "shared_event_cpu_gpu_roundtrip_us p50=%.1f p90=%.1f p99=%.1f", lat[N/2], lat[N*9/10], lat[N*99/100]))

// CPU<->GPU via shared buffer atomic: one-shot visibility test
let src2 = """
#include <metal_stdlib>
using namespace metal;
kernel void k_ping(device atomic_uint* flag [[buffer(0)]], device atomic_uint* ack [[buffer(1)]]) {
  uint spin = 0;
  while (atomic_load_explicit(flag, memory_order_relaxed) == 0 && spin < 200000000u) { spin++; }
  atomic_store_explicit(ack, atomic_load_explicit(flag, memory_order_relaxed), memory_order_relaxed);
}
"""
let lib2 = try! dev.makeLibrary(source: src2, options: opts)
let p2 = try! dev.makeComputePipelineState(function: lib2.makeFunction(name: "k_ping")!)
let fb = dev.makeBuffer(length: 4, options: .storageModeShared)!
let ab = dev.makeBuffer(length: 4, options: .storageModeShared)!
let f = fb.contents().bindMemory(to: UInt32.self, capacity: 1)
let a = ab.contents().bindMemory(to: UInt32.self, capacity: 1)
f[0] = 0; a[0] = 0
let cb = q.makeCommandBuffer()!
let e = cb.makeComputeCommandEncoder()!
e.setComputePipelineState(p2); e.setBuffer(fb, offset:0, index:0); e.setBuffer(ab, offset:0, index:1)
e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1))
e.endEncoding(); cb.commit()
usleep(20000)
f[0] = 42
let deadline = CFAbsoluteTimeGetCurrent() + 2.0
while a[0] == 0 && CFAbsoluteTimeGetCurrent() < deadline { }
print("ping_flag_ack=\(a[0]) timedOut=\(a[0] == 0)")
cb.waitUntilCompleted()
print("ping_cb_error=\(String(describing: cb.error))")
