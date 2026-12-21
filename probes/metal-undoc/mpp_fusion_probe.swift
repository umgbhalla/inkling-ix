import Foundation
import Metal
setbuf(stdout, nil)
// Run inside ixprobe. Compare MPP plain+separate epilogue vs fused cooperative-tensor epilogue.
let libPath = CommandLine.arguments[1]
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
let pPy = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "mpp_gemm_plain")!)
let pFy = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "mpp_gemm_fused")!)
let pEy = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "epilogue_relu_add")!)
let q = dev.makeMTL4CommandQueue()!
func mkTensor(_ buf: MTLBuffer, _ dims: [Int], _ dt: MTLTensorDataType) -> MTLTensor {
  let d = MTLTensorDescriptor(); d.dimensions = MTLTensorExtents(__rank: 2, values: dims)!; d.strides = MTLTensorExtents(__rank: 2, values: [1, dims[0]])!
  d.dataType = dt; d.usage = .compute; d.storageMode = .shared; d.resourceOptions = []
  return try! buf.makeTensor(descriptor: d, offset: 0)
}
for (M,N,K,reps) in [(64,1152,2304,20),(128,3072,2304,10),(512,3072,2304,5),(2304,1152,2304,2),(1024,1024,1024,5),(2048,2048,2048,2),(4096,4096,4096,1)] {
  let ab = dev.makeBuffer(length: K*M*2, options: .storageModeShared)!
  let bb = dev.makeBuffer(length: N*K*2, options: .storageModeShared)!
  let cbBase = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
  let cbFused = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
  let cbSep = dev.makeBuffer(length: N*M*4, options: .storageModeShared)!
  // deterministic small values (fp16 bits): use repeating pattern bytes 0x2c/0x34 (~small)
  let ap = ab.contents().bindMemory(to: UInt16.self, capacity: K*M)
  let bp = bb.contents().bindMemory(to: UInt16.self, capacity: N*K)
  for i in 0..<(K*M) { ap[i] = Float16(Float((i % 7) - 3) * 0.0625).bitPattern }
  for i in 0..<(N*K) { bp[i] = Float16(Float((i % 5) - 2) * 0.0625).bitPattern }
  memset(cbBase.contents(), 0, N*M*4); memset(cbFused.contents(), 0, N*M*4); memset(cbSep.contents(), 0, N*M*4)
  let ta = mkTensor(ab, [K,M], .float16), tb = mkTensor(bb, [N,K], .float16)
  let tcB = mkTensor(cbBase, [N,M], .float32), tcF = mkTensor(cbFused, [N,M], .float32), tcS = mkTensor(cbSep, [N,M], .float32)
  let rsd = MTLResidencySetDescriptor(); rsd.initialCapacity = 16
  let rs = try! dev.makeResidencySet(descriptor: rsd)
  for x in [ab,bb,cbBase,cbFused,cbSep,ta,tb,tcB,tcF,tcS] as [MTLAllocation] { rs.addAllocation(x) }
  rs.commit()
  func mkTable(_ cTensor: MTLTensor, _ cinBuf: MTLBuffer?, _ coutBuf: MTLBuffer?) -> MTL4ArgumentTable {
    let d = MTL4ArgumentTableDescriptor(); d.maxBufferBindCount = 6
    let at = try! dev.makeArgumentTable(descriptor: d)
    at.setResource(ta.gpuResourceID, bufferIndex: 0); at.setResource(tb.gpuResourceID, bufferIndex: 1); at.setResource(cTensor.gpuResourceID, bufferIndex: 2)
    return at
  }
  // separate tables: MPP table indices 0..2 tensors; epilogue table needs raw buffers at 0..1; use two tables and set per encoder
  let atF = mkTable(tcF, nil, nil)
  let atB = mkTable(tcB, nil, nil)
  let epiD = MTL4ArgumentTableDescriptor(); epiD.maxBufferBindCount = 4
  let atE = try! dev.makeArgumentTable(descriptor: epiD)
  atE.setAddress(cbBase.gpuAddress, index: 0); atE.setAddress(cbSep.gpuAddress, index: 1)
  let alloc = dev.makeCommandAllocator()!, cmd = dev.makeCommandBuffer()!
  let total = N*M
  func runPlain(_ r: Int) -> Double {
    cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
    let enc = cmd.makeComputeCommandEncoder()!; enc.setComputePipelineState(pPy); enc.setArgumentTable(atB)
    for _ in 0..<r { enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)) }
    enc.endEncoding(); cmd.endCommandBuffer()
    let ev = dev.makeSharedEvent()!; let t0 = CFAbsoluteTimeGetCurrent()
    q.commit([cmd]); q.signalEvent(ev, value: 1); while ev.signaledValue < 1 { }
    return CFAbsoluteTimeGetCurrent() - t0
  }
  func runFused(_ r: Int) -> Double {
    cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
    let enc = cmd.makeComputeCommandEncoder()!; enc.setComputePipelineState(pFy); enc.setArgumentTable(atF)
    for _ in 0..<r { enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: N/32, height: M/64, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)) }
    enc.endEncoding(); cmd.endCommandBuffer()
    let ev = dev.makeSharedEvent()!; let t0 = CFAbsoluteTimeGetCurrent()
    q.commit([cmd]); q.signalEvent(ev, value: 1); while ev.signaledValue < 1 { }
    return CFAbsoluteTimeGetCurrent() - t0
  }
  func runEpilogue(_ r: Int) -> Double {
    cmd.beginCommandBuffer(allocator: alloc); cmd.useResidencySet(rs)
    let enc = cmd.makeComputeCommandEncoder()!; enc.setComputePipelineState(pEy); enc.setArgumentTable(atE)
    for _ in 0..<r { enc.dispatchThreadgroups(threadgroupsPerGrid: MTLSize(width: (total + 255)/256, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)) }
    enc.endEncoding(); cmd.endCommandBuffer()
    let ev = dev.makeSharedEvent()!; let t0 = CFAbsoluteTimeGetCurrent()
    q.commit([cmd]); q.signalEvent(ev, value: 1); while ev.signaledValue < 1 { }
    return CFAbsoluteTimeGetCurrent() - t0
  }
  // correctness: plain then epilogue in separate synchronized steps vs fused
  _ = runFused(1)
  _ = runPlain(1)
  _ = runEpilogue(1)
  let pf = cbFused.contents().bindMemory(to: Float.self, capacity: total)
  let ps = cbSep.contents().bindMemory(to: Float.self, capacity: total)
  var maxDiff: Float = 0
  for i in 0..<total { let d = abs(pf[i]-ps[i]); if d > maxDiff { maxDiff = d } }
  _ = runPlain(1); _ = runEpilogue(1); _ = runFused(1)
  var tp: [Double] = [], tf: [Double] = [], te: [Double] = []
  for _ in 0..<5 { tp.append(runPlain(reps)); tf.append(runFused(reps)); te.append(runEpilogue(reps)) }
  let mp = tp.sorted()[2], mf = tf.sorted()[2], me = te.sorted()[2]
  print(String(format: "FUSION M=%d N=%d K=%d reps=%d maxDiff=%.3g plain_ms=%.3f fused_ms=%.3f epi_ms=%.3f plain+epi/fused=%.3fx", M,N,K,reps,maxDiff,mp*1000,mf*1000,me*1000,(mp+me)/mf))
}
