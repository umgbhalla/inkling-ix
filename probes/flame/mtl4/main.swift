// Can Metal 4 time each dispatch inside one encoder, and what do its barriers cost? A chain of N light stages,
// each reading what the stage before wrote, run four ways: Metal 3, Metal 4, and Metal 4 with timestamps.
import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let light = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "light")!)
let warmP = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "warm")!)
let a = dev.makeBuffer(length: 1 << 20, options: .storageModeShared)!, b = dev.makeBuffer(length: 1 << 20, options: .storageModeShared)!
let big = dev.makeBuffer(length: 64 << 20, options: .storageModeShared)!, out = dev.makeBuffer(length: 1 << 20, options: .storageModeShared)!
memset(big.contents(), 0, big.length)
let q3 = dev.makeCommandQueue()!, q4 = dev.makeMTL4CommandQueue()!
let rd = MTLResidencySetDescriptor(); rd.initialCapacity = 4
let rs = try! dev.makeResidencySet(descriptor: rd)
rs.addAllocations([a, b, big, out]); rs.commit(); rs.requestResidency(); q4.addResidencySet(rs)
let hd = MTL4CounterHeapDescriptor(); hd.type = .timestamp; hd.count = 1024
let heap = try! dev.makeCounterHeap(descriptor: hd)
let ad = MTL4ArgumentTableDescriptor(); ad.maxBufferBindCount = 2
let tables = (0..<2).map { i -> MTL4ArgumentTable in
    let t = try! dev.makeArgumentTable(descriptor: ad)
    t.setAddress((i == 0 ? a : b).gpuAddress, index: 0); t.setAddress((i == 0 ? b : a).gpuAddress, index: 1)
    return t
}
let allocator = dev.makeCommandAllocator()!
let N = 200
func size(_ n: Int) -> MTLSize { MTLSize(width: n, height: 1, depth: 1) }
var spent = 0.0
func warm() {
    let cb = q3.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(warmP); e.setBuffer(big, offset: 0, index: 0); e.setBuffer(out, offset: 0, index: 1)
    for _ in 0..<60 { e.dispatchThreadgroups(size(1024), threadsPerThreadgroup: size(32)) }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted(); spent += cb.gpuEndTime - cb.gpuStartTime
}
func metal3(_ groups: Int, _ threads: Int) -> Double {
    let cb = q3.makeCommandBuffer()!, pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    e.setComputePipelineState(light)
    for i in 0..<N {
        e.setBuffer(i % 2 == 0 ? a : b, offset: 0, index: 0); e.setBuffer(i % 2 == 0 ? b : a, offset: 0, index: 1)
        e.dispatchThreadgroups(size(groups), threadsPerThreadgroup: size(threads))
        e.memoryBarrier(scope: .buffers)
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let x = cb.error { print("error", x); exit(1) }
    spent += cb.gpuEndTime - cb.gpuStartTime
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(N)
}
func metal4(_ groups: Int, _ threads: Int, stamp: MTL4TimestampGranularity?) -> (Double, [UInt64]) {
    allocator.reset()
    heap.invalidateCounterRange(0..<(N + 1))
    let cb = dev.makeCommandBuffer()!
    cb.beginCommandBuffer(allocator: allocator)
    let e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(light)
    if let stamp { e.writeTimestamp(granularity: stamp, counterHeap: heap, index: 0) }
    for i in 0..<N {
        e.setArgumentTable(tables[i % 2])
        e.dispatchThreadgroups(threadgroupsPerGrid: size(groups), threadsPerThreadgroup: size(threads))
        e.barrier(afterEncoderStages: .dispatch, beforeEncoderStages: .dispatch, visibilityOptions: .device)
        if let stamp { e.writeTimestamp(granularity: stamp, counterHeap: heap, index: i + 1) }
    }
    e.endEncoding(); cb.endCommandBuffer()
    let done = DispatchSemaphore(value: 0), options = MTL4CommitOptions()
    var t = 0.0
    options.addFeedbackHandler { f in
        if let x = f.error { print("error", x); exit(1) }
        t = f.gpuEndTime - f.gpuStartTime; done.signal()
    }
    q4.commit([cb], options: options)
    if done.wait(timeout: .now() + 5) == .timedOut { print("timeout"); exit(1) }
    spent += t
    var stamps: [UInt64] = []
    if stamp != nil, let d = try? heap.resolveCounterRange(0..<(N + 1)) { stamps = d.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) } }
    return (t * 1e6 / Double(N), stamps)
}
func check(_ groups: Int, _ threads: Int, _ start: Float) -> Bool {
    let p = a.contents().bindMemory(to: Float.self, capacity: groups * threads)
    return (0..<groups * threads).allSatisfy { p[$0] == start + Float(N) }
}
func reset() { memset(a.contents(), 0, a.length); memset(b.contents(), 0, b.length) }
func median(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
print("frequency \(dev.queryTimestampFrequency()) entry \(dev.size(ofCounterHeapEntry: .timestamp))")
for (g, th) in [(1, 32), (1, 256), (40, 32)] {
    var r: [[Double]] = [[], [], [], []], bad = 0, last: [UInt64] = [], relaxed: [UInt64] = []
    for round in 0..<7 {
        warm()
        for k in round % 2 == 0 ? [0, 1, 2, 3] : [3, 2, 1, 0] {
            reset()
            switch k {
            case 0: r[0].append(metal3(g, th))
            case 1: r[1].append(metal4(g, th, stamp: nil).0)
            case 2: let x = metal4(g, th, stamp: .relaxed); r[2].append(x.0); relaxed = x.1
            default: let x = metal4(g, th, stamp: .precise); r[3].append(x.0); last = x.1
            }
            if !check(g, th, 0) { bad += 1 }
        }
    }
    let d = zip(last.dropFirst(), last).map { Double($0 &- $1) * 1e6 / Double(dev.queryTimestampFrequency()) }
    print(String(format: "groups=%d threads=%d us per stage: metal3 %.3f metal4 %.3f relaxed %.3f precise %.3f bad=%d", g, th,
                 median(r[0]), median(r[1]), median(r[2]), median(r[3]), bad))
    print(String(format: "   precise stamps: median %.3f us min %.3f max %.3f, distinct %d of %d; relaxed distinct %d", median(d), d.min()!, d.max()!,
                 Set(last).count, last.count, Set(relaxed).count))
}
print(String(format: "gpu_ms %.1f", spent * 1e3))
