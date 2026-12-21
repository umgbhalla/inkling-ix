import Foundation
import Metal
setbuf(stdout, nil)
// Usage: mpp_bench_arg <metallib> <M> <N> <K> <reps>
let args = CommandLine.arguments
let libPath = args[1]
let M = Int(args[2])!, N = Int(args[3])!, K = Int(args[4])!, reps = Int(args[5])!
let dev = MTLCreateSystemDefaultDevice()!
let lib: MTLLibrary
do { lib = try dev.makeLibrary(URL: URL(fileURLWithPath: libPath)) } catch { print("LOAD_LIB_FAIL \(error)"); exit(2) }
guard let fn = lib.makeFunction(name: "mpp_gemm") else { print("NO_FN"); exit(3) }
let pipe: MTLComputePipelineState
do { pipe = try dev.makeComputePipelineState(function: fn) } catch { print("PIPE_FAIL \(error)"); exit(4) }
guard let q = dev.makeMTL4CommandQueue() else { print("QUEUE_FAIL"); exit(5) }
let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
// fill 1.0 half pattern only when checking; for timing zeros okay
memset(ab.contents(), 0x3c, K*M*2); memset(bb.contents(), 0x3c, N*K*2); memset(cb.contents(), 0, N*M*4)
func makeTensor(_ buf: MTLBuffer, _ dims: [Int], _ dtype: MTLTensorDataType) -> MTLTensor {
  let desc = MTLTensorDescriptor()
  desc.dimensions = MTLTensorExtents(__rank: dims.count, values: dims)!
  let strides = [1, dims[0]]
  desc.strides = MTLTensorExtents(__rank: dims.count, values: strides)!
  desc.dataType = dtype; desc.usage = .compute; desc.storageMode = .shared; desc.resourceOptions = []
  return try! buf.makeTensor(descriptor: desc, offset: 0)
}
let ta = makeTensor(ab, [K, M], .bfloat16), tb = makeTensor(bb, [N, K], .bfloat16), tc = makeTensor(cb, [N, M], .float32)
let rsDesc = MTLResidencySetDescriptor(); rsDesc.initialCapacity = 8
let rs = try! dev.makeResidencySet(descriptor: rsDesc)
rs.addAllocation(ab); rs.addAllocation(bb); rs.addAllocation(cb); rs.addAllocation(ta); rs.addAllocation(tb); rs.addAllocation(tc); rs.commit()
let alloc = dev.makeCommandAllocator()!, cmd = dev.makeCommandBuffer()!
let atDesc = MTL4ArgumentTableDescriptor(); atDesc.maxBufferBindCount = 4
let at = try! dev.makeArgumentTable(descriptor: atDesc)
at.setResource(ta.gpuResourceID, bufferIndex: 0); at.setResource(tb.gpuResourceID, bufferIndex: 1); at.setResource(tc.gpuResourceID, bufferIndex: 2)
func run(_ r: Int) -> Double {
  cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
  let enc = cmd.makeComputeCommandEncoder()!
  enc.setComputePipelineState(pipe); enc.setArgumentTable(at)
  for _ in 0..<r { enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)) }
  enc.endEncoding(); cmd.endCommandBuffer()
  let ev = dev.makeSharedEvent()!
  let t0 = CFAbsoluteTimeGetCurrent()
  q.commit([cmd]); q.signalEvent(ev, value: 1)
  while ev.signaledValue < 1 { }
  return CFAbsoluteTimeGetCurrent() - t0
}
_ = run(1)
var ts: [Double] = []
for _ in 0..<5 { ts.append(run(reps)) }
let secs = ts.sorted()[2]
let tf = Double(2*M*N*K) * Double(reps) / secs / 1e12
print(String(format: "MPP lib=%@ M=%d N=%d K=%d reps=%d median_s=%.4f TFLOPS=%.2f", (libPath as NSString).lastPathComponent, M, N, K, reps, secs, tf))
