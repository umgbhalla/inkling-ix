import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: "probes/mpp_gemm.metallib"))
let fn = lib.makeFunction(name: "mpp_gemm")!
let pipe = try! dev.makeComputePipelineState(function: fn)
let q = dev.makeMTL4CommandQueue()!

func bench(M: Int, N: Int, K: Int, reps: Int) -> Double {
  let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
  let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
  let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
  memset(ab.contents(), 0x3c, K*M*2) // 0x3c3c ~ 1.0 half-ish
  memset(bb.contents(), 0x3c, N*K*2)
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
  let ta = makeTensor(ab, [K, M], .float16)
  let tb = makeTensor(bb, [N, K], .float16)
  let tc = makeTensor(cb, [N, M], .float32)
  let rsDesc = MTLResidencySetDescriptor(); rsDesc.initialCapacity = 8
  let rs = try! dev.makeResidencySet(descriptor: rsDesc)
  rs.addAllocation(ab); rs.addAllocation(bb); rs.addAllocation(cb); rs.addAllocation(ta); rs.addAllocation(tb); rs.addAllocation(tc); rs.commit()
  let alloc = dev.makeCommandAllocator()!
  let cmd = dev.makeCommandBuffer()!
  let atDesc = MTL4ArgumentTableDescriptor(); atDesc.maxBufferBindCount = 4
  let at = try! dev.makeArgumentTable(descriptor: atDesc)
  at.setResource(ta.gpuResourceID, bufferIndex: 0)
  at.setResource(tb.gpuResourceID, bufferIndex: 1)
  at.setResource(tc.gpuResourceID, bufferIndex: 2)
  func run(_ r: Int) -> Double {
    cmd.beginCommandBuffer(allocator: alloc)
    cmd.useResidencySet(rs)
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    enc.setArgumentTable(at)
    for _ in 0..<r {
      enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
    }
    enc.endEncoding()
    cmd.endCommandBuffer()
    let ev = dev.makeSharedEvent()!
    let t0 = CFAbsoluteTimeGetCurrent()
    q.commit([cmd])
    q.signalEvent(ev, value: 1)
    while ev.signaledValue < 1 { }
    return CFAbsoluteTimeGetCurrent() - t0
  }
  _ = run(1)
  var ts: [Double] = []
  for _ in 0..<5 { ts.append(run(reps)) }
  let t = ts.sorted()[2]
  return Double(2 * M * N * K) * Double(reps) / t / 1e12
}
for (m,n,k,reps) in [(256,256,256,100),(512,512,512,40),(1024,1024,1024,10),(2048,2048,2048,5),(4096,4096,4096,2),(4096,2048,2048,2),(1,1152,2304,200)] {
  let tf = bench(M: m, N: n, K: k, reps: reps)
  print(String(format: "MPP half->f32 M=%d N=%d K=%d TFLOPS=%.2f", m, n, k, tf))
}
