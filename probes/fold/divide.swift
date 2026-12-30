// swiftc -O divide.swift && ./divide LIB
import Metal
let d = MTLCreateSystemDefaultDevice()!, q = d.makeCommandQueue()!
let lib = try! d.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
struct Args { var base: UInt32; var c: Float }
func run(_ name: String, _ c: Float, _ slices: Range<UInt64>, _ label: String) {
    let p = try! d.makeComputePipelineState(function: lib.makeFunction(name: name)!), n = 1 << 26
    let out = d.makeBuffer(length: 16, options: .storageModeShared)!, o = out.contents().bindMemory(to: UInt32.self, capacity: 4)
    o[0] = 0; o[1] = 999; o[2] = 0; o[3] = 0
    var gpu = 0.0
    for s in slices {
        var a = Args(base: UInt32(truncatingIfNeeded: s * UInt64(n)), c: c)
        let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(p); e.setBuffer(out, offset: 0, index: 0); e.setBytes(&a, length: 8, index: 1)
        e.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        gpu += cb.gpuEndTime - cb.gpuStartTime
        if gpu > 1.5 { usleep(1_500_000); gpu = 0 }
    }
    print("\(label): \(UInt64(slices.count) * UInt64(n)) values, \(o[0]) differ, exponent fields \(o[1])...\(o[2]), plain x*r differs \(o[3])")
}
run("constant_all", Float(5).squareRoot(), 0..<64, "x / sqrt(5)")
run("constant_all", 3, 0..<64, "x / 3")
run("constant_all", Float(128).squareRoot(), 0..<64, "x / sqrt(128)")
run("constant_all", 25, 0..<64, "x / 25")
run("constant_all", 48, 0..<64, "x / 48")
run("shared_random", 0, 0..<64, "x / z")
run("reciprocal_all", 0, 15..<32, "1 / b from 2^-7 up")
