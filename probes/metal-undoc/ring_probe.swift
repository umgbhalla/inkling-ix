import Foundation
import Metal
setbuf(stdout, nil)
// MTL4CommandQueue pipelined ring of 4 allocators/command buffers vs sync, 8 dispatches per step.
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid == 999999u) out[0] = 1.0f; }
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
let outb = dev.makeBuffer(length: 64, options: .storageModeShared)!
let q4 = dev.makeMTL4CommandQueue()!
let rsDesc = MTLResidencySetDescriptor(); rsDesc.initialCapacity = 4
let rs = try! dev.makeResidencySet(descriptor: rsDesc); rs.addAllocation(outb); rs.commit()
q4.addResidencySet(rs)
let atDesc = MTL4ArgumentTableDescriptor(); atDesc.maxBufferBindCount = 2
let at = try! dev.makeArgumentTable(descriptor: atDesc); at.setAddress(outb.gpuAddress, index: 0)
let DISP = 8, N = 200, RING = 4
let ev = dev.makeSharedEvent()!
func encode(_ alloc: MTL4CommandAllocator, _ cb: MTL4CommandBuffer) {
  cb.beginCommandBuffer(allocator: alloc); cb.useResidencySet(rs)
  let e = cb.makeComputeCommandEncoder()!; e.setComputePipelineState(pipe); e.setArgumentTable(at)
  for _ in 0..<DISP { e.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width:1,height:1,depth:1), threadsPerThreadgroup: MTLSize(width:32,height:1,depth:1)) }
  e.endEncoding(); cb.endCommandBuffer()
}
// sync
let allocS = dev.makeCommandAllocator()!, cbS = dev.makeCommandBuffer()!
var sync: [Double] = []
for r in 1...N {
  encode(allocS, cbS)
  let t0 = CFAbsoluteTimeGetCurrent(); q4.commit([cbS]); q4.signalEvent(ev, value: UInt64(r))
  while ev.signaledValue < UInt64(r) { }
  sync.append((CFAbsoluteTimeGetCurrent()-t0)*1e6)
}
sync.sort()
// ring pipeline: keep RING command buffers in flight
var allocs: [MTL4CommandAllocator] = [], cbs: [MTL4CommandBuffer] = [], evs: [MTLSharedEvent] = []
for _ in 0..<RING { allocs.append(dev.makeCommandAllocator()!); cbs.append(dev.makeCommandBuffer()!); evs.append(dev.makeSharedEvent()!) }
let t0 = CFAbsoluteTimeGetCurrent()
var vals = [UInt64](repeating: 0, count: RING)
for step in 0..<N {
  let s = step % RING
  if step >= RING { let v = vals[s]; while evs[s].signaledValue < v { } }
  encode(allocs[s], cbs[s])
  vals[s] += 1
  q4.commit([cbs[s]]); q4.signalEvent(evs[s], value: vals[s])
}
for s in 0..<RING { while evs[s].signaledValue < vals[s] { } }
let ringUs = (CFAbsoluteTimeGetCurrent() - t0) * 1e6 / Double(N)
print(String(format: "RING sync_p50=%.1f us ring_per_step=%.1f us speedup=%.2fx (RING=%d DISP=%d N=%d)", sync[N/2], ringUs, sync[N/2]/ringUs, RING, DISP, N))
