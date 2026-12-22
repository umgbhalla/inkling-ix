// Standalone comparison. The shipping engine never imports this file.
import Foundation
import Metal

let paths = CommandLine.arguments
precondition(paths.count == 3, "usage: pair BASE.metallib COMPACT.metallib")
let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!

func pipeline(_ path: String, _ name: String) throws -> MTLComputePipelineState {
    let library = try device.makeLibrary(URL: URL(fileURLWithPath: path))
    let p = try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
    precondition(p.threadExecutionWidth == 32 && p.maxTotalThreadsPerThreadgroup >= 256)
    return p
}

let base = try pipeline(paths[1], "attention_chunk")
let compact = try pipeline(paths[2], "attention_chunk_compact")

func floats(_ count: Int, _ scale: Float) -> MTLBuffer {
    let buffer = device.makeBuffer(length: count * 4, options: .storageModeShared)!
    let p = buffer.contents().bindMemory(to: Float.self, capacity: count)
    for i in 0..<count { p[i] = Float((i &* 257) % 8191 - 4095) * scale }
    return buffer
}

func cache(_ rows: Int, _ multiplier: Int) -> MTLBuffer {
    let count = rows * 1024
    let buffer = device.makeBuffer(length: count * 2, options: .storageModeShared)!
    let p = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
    for i in 0..<count {
        let x = Float((i * multiplier) % 1013 - 506) / 512
        p[i] = UInt16(x.bitPattern >> 16)
    }
    return buffer
}

func median(_ times: [Double]) -> Double {
    let t = times.sorted()
    return (t[t.count / 2] + t[(t.count - 1) / 2]) / 2
}

func test(pos: Int, window: Int, n: Int) throws {
    let cap = max(1280, pos + n), stride = 24 * cap
    let words = n * stride
    let score = device.makeBuffer(length: words * 4, options: .storageModeShared)!
    let out = device.makeBuffer(length: words * 4, options: .storageModeShared)!
    let buffers = [floats(words, 0.0003), cache(cap, 127), cache(cap, 317),
                   floats(words, 0.0002), floats(words, 0.0004), floats(words, 0.0005), score, out]
    var args = SIMD4(UInt32(pos), UInt32(stride), UInt32(cap), UInt32(window))

    func run(_ p: MTLComputePipelineState, pitch: Int, repetitions: Int) throws -> Double {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(p)
        for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
        enc.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 8)
        for _ in 0..<repetitions {
            enc.dispatchThreadgroups(MTLSize(width: n * pitch, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            enc.memoryBarrier(scope: .buffers)
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
        precondition(cb.status == .completed && cb.gpuEndTime > cb.gpuStartTime)
        return (cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(repetitions)
    }

    // Poison the whole stride. Compare every bit, including score and output
    // padding. Check the baseline writes every active value and no padding.
    func poison() {
        for b in [score, out] { memset(b.contents(), 0xff, b.length) }
    }
    poison()
    _ = try run(base, pitch: 24, repetitions: 1)
    let s = score.contents().bindMemory(to: UInt32.self, capacity: words)
    let y = out.contents().bindMemory(to: UInt32.self, capacity: words)
    for t in 0..<n {
        let len = window == 0 ? pos + t + 1 : min(window, pos + t + 1)
        for i in 0..<stride {
            let j = t * stride + i
            precondition(i % cap < len ? Float(bitPattern: s[j]).isFinite : s[j] == UInt32.max)
            precondition(i < 3072 ? Float(bitPattern: y[j]).isFinite : y[j] == UInt32.max)
        }
    }
    let reference = [score, out].map { Data(bytes: $0.contents(), count: $0.length) }
    poison()
    _ = try run(compact, pitch: 8, repetitions: 1)
    for (data, b) in zip(reference, [score, out]) {
        precondition(data.withUnsafeBytes { memcmp($0.baseAddress!, b.contents(), b.length) == 0 },
                     "Mismatch at start \(pos), window \(window), width \(n)")
    }
    let reps = n >= 64 ? 2 : 8
    var a = [Double](), b = [Double](), changes = [Double]()
    for _ in 0..<7 {
        let a0 = try run(base, pitch: 24, repetitions: reps)
        let b0 = try run(compact, pitch: 8, repetitions: reps)
        let b1 = try run(compact, pitch: 8, repetitions: reps)
        let a1 = try run(base, pitch: 24, repetitions: reps)
        a.append((a0 + a1) / 2)
        b.append((b0 + b1) / 2)
        changes.append(100 * ((b0 + b1) / (a0 + a1) - 1))
    }
    print(String(format: "pos=%d win=%d n=%d bytes_equal=%d base_us=%.3f compact_us=%.3f paired_pct=%+.2f [M]",
                 pos, window, n, out.length + score.length, median(a), median(b), median(changes)))
    print("Paired changes % [M]", changes.map { String(format: "%.2f", $0) }.joined(separator: " "))
}

for (pos, window, n) in [(0, 1024, 1), (900, 1024, 8), (1020, 1024, 13), (1276, 1024, 13),
                         (1200, 0, 8), (1020, 0, 13), (0, 1024, 128), (896, 1024, 128), (1024, 0, 128)] {
    try autoreleasepool { try test(pos: pos, window: window, n: n) }
}
