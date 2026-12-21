import Foundation
import Metal
import Darwin
setbuf(stdout, nil)
let scratch = ProcessInfo.processInfo.environment["IX_SCRATCH"] ?? NSTemporaryDirectory()
let path = (scratch as NSString).appendingPathComponent("mmap_probe.bin")
let MB = 128
let total = MB * 1024 * 1024
let fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0o600)
var chunk = [UInt8](repeating: 3, count: 1024*1024)
for _ in 0..<MB { _ = chunk.withUnsafeBytes { write(fd, $0.baseAddress!, 1024*1024) } }
fsync(fd)
let ptr = mmap(nil, total, PROT_READ, MAP_PRIVATE, fd, 0)!
close(fd)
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
let n4 = UInt32(total/16)
let outb = dev.makeBuffer(length: 2048*256*4, options: .storageModeShared)!
func run(_ buf: MTLBuffer, _ reps: Int) -> Double {
  let cb = q.makeCommandBuffer()!
  for _ in 0..<reps {
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(pipe); e.setBuffer(buf, offset:0, index:0); e.setBuffer(outb, offset:0, index:1)
    var n = n4; e.setBytes(&n, length: 4, index: 2)
    e.dispatchThreadgroups(MTLSize(width: 2048, height:1, depth:1), threadsPerThreadgroup: MTLSize(width: 256, height:1, depth:1)); e.endEncoding()
  }
  cb.commit(); cb.waitUntilCompleted(); return cb.gpuEndTime - cb.gpuStartTime
}
// copied shared buffer
let shared = dev.makeBuffer(length: total, options: .storageModeShared)!
let t0 = CFAbsoluteTimeGetCurrent()
memcpy(shared.contents(), ptr, total)
let copyMs = (CFAbsoluteTimeGetCurrent() - t0) * 1000
// no-copy mmap buffer
let mmapBuf = dev.makeBuffer(bytesNoCopy: ptr, length: total, options: .storageModeShared, deallocator: nil)!
// cold first pass timing (GPU fault-in)
let coldMmap = run(mmapBuf, 1)
let coldShared = run(shared, 1)
_ = run(mmapBuf, 2); _ = run(shared, 2)
var tm: [Double] = [], ts: [Double] = []
for _ in 0..<5 { tm.append(run(mmapBuf, 10)); ts.append(run(shared, 10)) }
let mm = tm.sorted()[2], ms = ts.sorted()[2]
print(String(format: "MMAP copy_MB=%d copy_ms=%.2f copy_GBps=%.2f cold_mmap_ms=%.2f cold_shared_ms=%.2f warm_mmap_GBps=%.1f warm_shared_GBps=%.1f", MB, copyMs, Double(total)/copyMs/1e6, coldMmap*1000, coldShared*1000, Double(total)*10/mm/1e9, Double(total)*10/ms/1e9))
try? FileManager.default.removeItem(atPath: path)
