import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "mpp_gemm")!)
let q = dev.makeMTL4CommandQueue()!
func bf16bits(_ f: Float) -> UInt16 { UInt16(f.bitPattern >> 16) }
let M = 64, N = 32, K = 256
let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
let ap = ab.contents().bindMemory(to: UInt16.self, capacity: K*M)
let bp = bb.contents().bindMemory(to: UInt16.self, capacity: N*K)
let cp = cb.contents().bindMemory(to: Float.self, capacity: N*M)
// A layout [K, M] in memory with strides [1,K]? Our tensor dims [K,M] strides [1,K] => element (k,m) at k + m*K? Wait MTL strides are elements between adjacent entries of each dim? earlier mpp_bench used dims [K,M], strides [1,K] for row? With dims first innermost, stride[0]=1, stride[1]=K => element (m_idx, k_idx)? Hmm we built arrays as A dims [K,M] with strides [1,K] meaning offset = idx0*1 + idx1*K; so idx0 is innermost K, idx1 is M. So A[k,m] at k + m*K (column-major). We'll fill accordingly.
for m in 0..<M { for k in 0..<K { ap[k + m*K] = (m == 0) ? bf16bits(1.0) : bf16bits(0.0) } }
// B dims [N,K] strides [1,N] => element (n,k) at n + k*N? Wait strides [1,dims[0]] = [1,N] means offset = n*1 + k*N; so n innermost. Fill B[n,k] at n + k*N.
for k in 0..<K { for n in 0..<N { bp[n + k*N] = (n == 0) ? (k == 0 ? bf16bits(2048.0) : bf16bits(1.0)) : bf16bits(0.0) } }
memset(cp, 0, N*M*4)
func mkTensor(_ buf: MTLBuffer, _ dims: [Int], _ dt: MTLTensorDataType = .bfloat16) -> MTLTensor {
  let d = MTLTensorDescriptor(); d.dimensions = MTLTensorExtents(__rank: 2, values: dims)!; d.strides = MTLTensorExtents(__rank: 2, values: [1, dims[0]])!
  d.dataType = dt; d.usage = .compute; d.storageMode = .shared; d.resourceOptions = []
  return try! buf.makeTensor(descriptor: d, offset: 0)
}
let ta = mkTensor(ab, [K,M]), tb = mkTensor(bb, [N,K]), tc = mkTensor(cb, [N,M], .float32)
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
print(String(format: "BF16NUM C[0,0]=%.1f (exact fp32=2303.0; bf16-accum would lose ones -> ~2048 or worse) C[1,0]=%.3f C[0,1]=%.3f", cp[0], cp[M], cp[64]))
