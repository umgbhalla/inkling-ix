import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k_touch(device uint* buf [[buffer(0)]], constant uint& npages [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  if (gid < npages) buf[gid * 4096] = gid;
}
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_touch")!)
let q = dev.makeCommandQueue()!
let chunk = 1024*1024*1024
let npages = UInt32(chunk / 16384)
var bufs: [MTLBuffer] = []
var total = 0
let maxTotal = 56 * chunk
print("recommendedMaxWorkingSetSize=\(dev.recommendedMaxWorkingSetSize) (\(Double(dev.recommendedMaxWorkingSetSize)/1073741824.0) GiB)")
while total < maxTotal {
  guard let b = dev.makeBuffer(length: chunk, options: .storageModeShared) else {
    print("makeBuffer_failed_at=\(total/chunk) GiB")
    break
  }
  let cb = q.makeCommandBuffer()!
  let e = cb.makeComputeCommandEncoder()!
  e.setComputePipelineState(pipe)
  e.setBuffer(b, offset: 0, index: 0)
  var n = npages; e.setBytes(&n, length: 4, index: 1)
  e.dispatchThreadgroups(MTLSize(width: 64, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 1024, height: 1, depth: 1))
  e.endEncoding()
  cb.commit(); cb.waitUntilCompleted()
  if let err = cb.error {
    print("gpu_touch_error_at=\(total/chunk) GiB err=\(err.localizedDescription)")
    break
  }
  bufs.append(b)
  total += chunk
  if total % (4*chunk) == 0 {
    let task = Process(); task.launchPath = "/usr/bin/vm_stat"; let pipe2 = Pipe(); task.standardOutput = pipe2; try? task.run(); task.waitUntilExit()
    let s = String(data: pipe2.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    let lines = s.split(separator: "\n").filter { $0.contains("Pages wired") || $0.contains("Pages free") || $0.contains("Swapouts") }.joined(separator: " | ")
    print("touched=\(total/chunk) GiB currentAllocated=\(String(format: "%.2f", Double(dev.currentAllocatedSize)/1073741824.0)) GiB \(lines)")
  }
}
print("total_gpu_touched=\(total/chunk) GiB")
bufs.removeAll()
