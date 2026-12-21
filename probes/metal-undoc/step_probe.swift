import Foundation
import Metal
setbuf(stdout, nil)
// Compare classic vs Metal 4 host submission for an 8-dispatch synchronous step.
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
  if (gid == 999999u) out[0] = 1.0f;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let outb = dev.makeBuffer(length: 64, options: .storageModeShared)!
let N = 300
let DISP = 8
// classic
let q = dev.makeCommandQueue()!
var tc: [Double] = []
for _ in 0..<N {
  let t0 = CFAbsoluteTimeGetCurrent()
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
  for _ in 0..<DISP { e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)) }
  e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
  tc.append((CFAbsoluteTimeGetCurrent()-t0)*1e6)
}
tc.sort()
print(String(format: "STEP classic_us p50=%.1f p90=%.1f p99=%.1f", tc[N/2], tc[N*9/10], tc[N*99/100]))
// MTL4
let q4 = dev.makeMTL4CommandQueue()!
let alloc = dev.makeCommandAllocator()!
let cb4 = dev.makeCommandBuffer()!
let rsDesc = MTLResidencySetDescriptor(); rsDesc.initialCapacity = 4
let rs = try! dev.makeResidencySet(descriptor: rsDesc); rs.addAllocation(outb); rs.commit()
q4.addResidencySet(rs)
let atDesc = MTL4ArgumentTableDescriptor(); atDesc.maxBufferBindCount = 2
let at = try! dev.makeArgumentTable(descriptor: atDesc)
at.setAddress(outb.gpuAddress, index: 0)
let ev = dev.makeSharedEvent()!
var t4: [Double] = []
for r in 1...N {
  let t0 = CFAbsoluteTimeGetCurrent()
  cb4.beginCommandBuffer(allocator: alloc); cb4.useResidencySet(rs)
  let e = cb4.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setArgumentTable(at)
  for _ in 0..<DISP { e.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)) }
  e.endEncoding(); cb4.endCommandBuffer()
  q4.commit([cb4]); q4.signalEvent(ev, value: UInt64(r))
  while ev.signaledValue < UInt64(r) { }
  t4.append((CFAbsoluteTimeGetCurrent()-t0)*1e6)
}
t4.sort()
print(String(format: "STEP mtl4_us p50=%.1f p90=%.1f p99=%.1f speedup=%.2fx", t4[N/2], t4[N*9/10], t4[N*99/100], tc[N/2]/t4[N/2]))
