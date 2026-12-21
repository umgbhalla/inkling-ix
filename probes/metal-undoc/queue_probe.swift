import Foundation
import Metal
setbuf(stdout, nil)
// Compare classic MTLCommandQueue vs MTL4CommandQueue empty-commit roundtrip latency.
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid == 999999u) out[0] = gid; }
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let outb = dev.makeBuffer(length: 64, options: .storageModeShared)!
let N = 500
// classic
let q = dev.makeCommandQueue()!
var tClassic: [Double] = []
for _ in 0..<N {
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
  e.dispatchThreadgroups(MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1))
  e.endEncoding()
  let t0 = CFAbsoluteTimeGetCurrent(); cb.commit(); cb.waitUntilCompleted()
  tClassic.append((CFAbsoluteTimeGetCurrent()-t0)*1e6)
}
tClassic.sort()
print(String(format: "QUEUE classic_us p50=%.1f p90=%.1f p99=%.1f", tClassic[N/2], tClassic[N*9/10], tClassic[N*99/100]))
// MTL4
let q4 = dev.makeMTL4CommandQueue()!
let alloc = dev.makeCommandAllocator()!
let cb4 = dev.makeCommandBuffer()!
let rsDesc = MTLResidencySetDescriptor(); rsDesc.initialCapacity = 4
let rs = try! dev.makeResidencySet(descriptor: rsDesc)
rs.addAllocation(outb); rs.commit()
let atDesc = MTL4ArgumentTableDescriptor(); atDesc.maxBufferBindCount = 2
let at = try! dev.makeArgumentTable(descriptor: atDesc)
at.setAddress(outb.gpuAddress, index: 0)
var t4: [Double] = []
for r in 1...N {
  cb4.beginCommandBuffer(allocator: alloc); cb4.useResidencySet(rs)
  let e = cb4.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe); e.setArgumentTable(at)
  e.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1))
  e.endEncoding(); cb4.endCommandBuffer()
  let ev = dev.makeSharedEvent()!
  let t0 = CFAbsoluteTimeGetCurrent()
  q4.commit([cb4]); q4.signalEvent(ev, value: 1)
  while ev.signaledValue < 1 { }
  t4.append((CFAbsoluteTimeGetCurrent()-t0)*1e6)
}
t4.sort()
print(String(format: "QUEUE mtl4_us p50=%.1f p90=%.1f p99=%.1f", t4[N/2], t4[N*9/10], t4[N*99/100]))
