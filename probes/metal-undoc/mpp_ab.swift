import Foundation
import Metal
setbuf(stdout, nil)
// usage: mpp_ab <metallib> <f16|bf16> ... (pairs)
let args = CommandLine.arguments
var variants: [(String, String, Bool)] = []
var i = 1
while i + 1 < args.count { variants.append(((args[i] as NSString).lastPathComponent, args[i], args[i+1] == "bf16")); i += 2 }
let dev = MTLCreateSystemDefaultDevice()!
let q = dev.makeMTL4CommandQueue()!
struct Runner {
  let pipe: MTLComputePipelineState; let ab: MTLBuffer; let bb: MTLBuffer; let cb: MTLBuffer; let ta: MTLTensor; let tb: MTLTensor; let tc: MTLTensor; let rs: MTLResidencySet; let alloc: MTL4CommandAllocator; let cmd: MTL4CommandBuffer; let at: MTL4ArgumentTable; let M: Int; let N: Int
  func run(_ reps: Int) -> Double {
    cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
    let enc = cmd.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe); enc.setArgumentTable(at)
    for _ in 0..<reps { enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)) }
    enc.endEncoding(); cmd.endCommandBuffer()
    let ev = dev.makeSharedEvent()!
    let t0 = CFAbsoluteTimeGetCurrent()
    q.commit([cmd]); q.signalEvent(ev, value: 1)
    while ev.signaledValue < 1 { }
    return CFAbsoluteTimeGetCurrent() - t0
  }
}
func makeRunner(_ libPath: String, _ isBf: Bool, M: Int, N: Int, K: Int) -> Runner {
  let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
  let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "mpp_gemm")!)
  let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
  let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
  let cb = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
  memset(ab.contents(), 0x3c, K*M*2); memset(bb.contents(), 0x3c, N*K*2); memset(cb.contents(), 0, N*M*4)
  let dt: MTLTensorDataType = isBf ? .bfloat16 : .float16
  func mk(_ buf: MTLBuffer, _ dims: [Int], _ dtype: MTLTensorDataType) -> MTLTensor {
    let d = MTLTensorDescriptor(); d.dimensions = MTLTensorExtents(__rank: 2, values: dims)!; d.strides = MTLTensorExtents(__rank: 2, values: [1, dims[0]])!
    d.dataType = dtype; d.usage = .compute; d.storageMode = .shared; d.resourceOptions = []
    return try! buf.makeTensor(descriptor: d, offset: 0)
  }
  let ta = mk(ab, [K,M], dt), tb = mk(bb, [N,K], dt), tc = mk(cb, [N,M], .float32)
  let rsd = MTLResidencySetDescriptor(); rsd.initialCapacity = 8
  let rs = try! dev.makeResidencySet(descriptor: rsd)
  rs.addAllocation(ab); rs.addAllocation(bb); rs.addAllocation(cb); rs.addAllocation(ta); rs.addAllocation(tb); rs.addAllocation(tc); rs.commit()
  let atd = MTL4ArgumentTableDescriptor(); atd.maxBufferBindCount = 4
  let at = try! dev.makeArgumentTable(descriptor: atd)
  at.setResource(ta.gpuResourceID, bufferIndex: 0); at.setResource(tb.gpuResourceID, bufferIndex: 1); at.setResource(tc.gpuResourceID, bufferIndex: 2)
  return Runner(pipe: pipe, ab: ab, bb: bb, cb: cb, ta: ta, tb: tb, tc: tc, rs: rs, alloc: dev.makeCommandAllocator()!, cmd: dev.makeCommandBuffer()!, at: at, M: M, N: N)
}
for (M,N,K,reps) in [(1024,1024,1024,5),(2048,2048,2048,2),(4096,4096,4096,1)] {
  let runners = variants.map { makeRunner($0.1, $0.2, M: M, N: N, K: K) }
  for r in runners { _ = r.run(5) } // warm all
  var ts = [[Double]](repeating: [], count: runners.count)
  for _ in 0..<5 {
    for (idx, r) in runners.enumerated() {
      ts[idx].append(r.run(reps))
    }
  }
  for (idx, v) in variants.enumerated() {
    let med = ts[idx].sorted()[2]
    let tf = Double(2*M*N*K) * Double(reps) / med / 1e12
    print(String(format: "MPP_AB %@ dtype=%@ M=%d reps=%d ms=%.3f TFLOPS=%.2f", v.0, v.2 ? "bf16" : "f16", M, reps, med*1000, tf))
  }
}
