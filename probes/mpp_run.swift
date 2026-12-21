import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: "probes/mpp_gemm.metallib"))
let fn = lib.makeFunction(name: "mpp_gemm")!
let pipe = try! dev.makeComputePipelineState(function: fn)
print("pipeline ok maxThreads=\(pipe.maxTotalThreadsPerThreadgroup) execWidth=\(pipe.threadExecutionWidth)")

let M = 256, N = 256, K = 256
func makeTensor(_ buf: MTLBuffer, _ dims: [Int], _ dtype: MTLTensorDataType) -> MTLTensor {
  let desc = MTLTensorDescriptor()
  desc.dimensions = MTLTensorExtents(__rank: dims.count, values: dims)!
  let strides = [1, dims[0]]
  desc.strides = MTLTensorExtents(__rank: dims.count, values: strides)!
  desc.dataType = dtype
  desc.usage = .compute
  desc.storageMode = .shared
  desc.resourceOptions = []
  return try! buf.makeTensor(descriptor: desc, offset: 0)
}
let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
let ta = makeTensor(ab, [K, M], .float16)
let tb = makeTensor(bb, [N, K], .float16)
let tc = makeTensor(cb, [N, M], .float32)
print("tensors created")
print("buf sizes \(ab.length) \(bb.length) \(cb.length)")
let ap = ab.contents().bindMemory(to: UInt16.self, capacity: K*M)
let bp = bb.contents().bindMemory(to: UInt16.self, capacity: N*K)
let cp = cb.contents().bindMemory(to: Float.self, capacity: N*M)
for i in 0..<(K*M) { ap[i] = Float16(1.0).bitPattern }
for i in 0..<(N*K) { bp[i] = Float16(1.0).bitPattern }
for i in 0..<(N*M) { cp[i] = 0 }

let rsDesc = MTLResidencySetDescriptor()
rsDesc.initialCapacity = 8
let rs = try! dev.makeResidencySet(descriptor: rsDesc)
rs.addAllocation(ab); rs.addAllocation(bb); rs.addAllocation(cb)
rs.addAllocation(ta); rs.addAllocation(tb); rs.addAllocation(tc)
rs.commit()

let q = dev.makeMTL4CommandQueue()!
let alloc = dev.makeCommandAllocator()!
let cmd = dev.makeCommandBuffer()!
let atDesc = MTL4ArgumentTableDescriptor()
atDesc.maxBufferBindCount = 4
let at = try! dev.makeArgumentTable(descriptor: atDesc)
at.setResource(ta.gpuResourceID, bufferIndex: 0)
at.setResource(tb.gpuResourceID, bufferIndex: 1)
at.setResource(tc.gpuResourceID, bufferIndex: 2)

func runOnce() -> Double {
  cmd.beginCommandBuffer(allocator: alloc)
  cmd.useResidencySet(rs)
  let enc = cmd.makeComputeCommandEncoder()!
  enc.setComputePipelineState(pipe)
  enc.setArgumentTable(at)
  enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: pipe.threadExecutionWidth * 4, height: 1, depth: 1))
  enc.endEncoding()
  cmd.endCommandBuffer()
  let ev = dev.makeSharedEvent()!
  let t0 = CFAbsoluteTimeGetCurrent()
  q.commit([cmd])
  q.signalEvent(ev, value: 1)
  while ev.signaledValue < 1 { }
  return CFAbsoluteTimeGetCurrent() - t0
}
let t = runOnce()
print("first run wall=\(t*1000)ms C[0]=\(cp[0]) C[last]=\(cp[N*M-1])")
