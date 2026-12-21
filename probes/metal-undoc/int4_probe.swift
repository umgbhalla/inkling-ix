import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
if #available(macOS 26.4, *) {
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
guard let fn = lib.makeFunction(name: "mpp_int4") else { print("NO_FN"); exit(2) }
let pipe: MTLComputePipelineState
do { pipe = try dev.makeComputePipelineState(function: fn) } catch { print("PIPE_FAIL \(error)"); exit(3) }
let q = dev.makeMTL4CommandQueue()!
let M = 64, N = 32, K = 32
let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
let cbufLen = K * 128 // K planes, each N nibbles padded to 128 B
let bb = dev.makeBuffer(length: cbufLen, options: .storageModeShared)!
let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
let ap = ab.contents().bindMemory(to: UInt16.self, capacity: K*M)
let bp = bb.contents().bindMemory(to: UInt8.self, capacity: cbufLen)
let cp = cb.contents().bindMemory(to: Float.self, capacity: N*M)
for m in 0..<M { for k in 0..<K { ap[k + m*K] = (m == 0) ? Float16(1.0).bitPattern : 0 } }
memset(bp, 0, cbufLen)
// K planes of 128 B; B[n=0,k] is low nibble of byte at offset 128*k (stride[1]=256 int4 elements).
// First 8 k values = -1 (0xf signed), next 24 = +1 (0x1). Signed sum=16, unsigned=32, high-first=0.
for k in 0..<K { bp[k*128] = (k < 8) ? 0xf : 0x1 }
memset(cp, 0, N*M*4)
func mk(_ buf: MTLBuffer, _ dims: [Int], _ strides: [Int], _ dt: MTLTensorDataType) -> MTLTensor? {
  let d = MTLTensorDescriptor(); d.dimensions = MTLTensorExtents(__rank: 2, values: dims)!; d.strides = MTLTensorExtents(__rank: 2, values: strides)!
  d.dataType = dt; d.usage = .compute; d.storageMode = .shared; d.resourceOptions = []
  do { return try buf.makeTensor(descriptor: d, offset: 0) } catch { print("TENSOR_FAIL \(dt.rawValue) \(error)"); return nil }
}
guard let ta = mk(ab, [K,M], [1,K], .float16), let tb = mk(bb, [N,K], [1,256], .int4), let tc = mk(cb, [N,M], [1,N], .float32) else { exit(4) }
let rsd = MTLResidencySetDescriptor(); rsd.initialCapacity = 8
let rs = try! dev.makeResidencySet(descriptor: rsd); rs.addAllocation(ab); rs.addAllocation(bb); rs.addAllocation(cb); rs.addAllocation(ta); rs.addAllocation(tb); rs.addAllocation(tc); rs.commit()
let atd = MTL4ArgumentTableDescriptor(); atd.maxBufferBindCount = 4
let at = try! dev.makeArgumentTable(descriptor: atd)
at.setResource(ta.gpuResourceID, bufferIndex: 0); at.setResource(tb.gpuResourceID, bufferIndex: 1); at.setResource(tc.gpuResourceID, bufferIndex: 2)
let alloc = dev.makeCommandAllocator()!, cmd = dev.makeCommandBuffer()!
cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
let e = cmd.makeComputeCommandEncoder()!; e.setComputePipelineState(pipe); e.setArgumentTable(at)
e.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
e.endEncoding(); cmd.endCommandBuffer()
let ev = dev.makeSharedEvent()!; q.commit([cmd]); q.signalEvent(ev, value: 1); while ev.signaledValue < 1 { }
print(String(format: "INT4 C[0,0]=%.1f (expect signed low-nibble sum=16.0; unsigned=32.0; high-nibble=0.0)", cp[0]))
} else { print("INT4 unavailable macOS < 26.4") }
