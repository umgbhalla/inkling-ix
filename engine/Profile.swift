// GPU time per stage of one token. Splitting encoders adds overhead, so read shares, not totals.
import Metal

final class Profile {
    private let samples: MTLCounterSampleBuffer
    private var stages: [[String]] = []

    init(_ device: MTLDevice) {
        let d = MTLCounterSampleBufferDescriptor()
        d.counterSet = device.counterSets!.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }!
        d.sampleCount = 4096
        d.storageMode = .shared
        samples = try! device.makeCounterSampleBuffer(descriptor: d)
    }
    func nextStage(_ pass: MTLComputePassDescriptor) {
        let a = pass.sampleBufferAttachments[0]!
        a.sampleBuffer = samples
        a.startOfEncoderSampleIndex = stages.count * 2
        a.endOfEncoderSampleIndex = stages.count * 2 + 1
        stages.append([])
    }
    func add(_ name: String) {
        if !stages[stages.count - 1].contains(name) { stages[stages.count - 1].append(name) }
    }
    /// Milliseconds per kind of stage, largest first.
    func report() {
        let data = try! samples.resolveCounterRange(0..<stages.count * 2)!
        let t = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
        var total: [String: (ms: Double, n: Int)] = [:], sum = 0.0
        for (i, names) in stages.enumerated() where !names.isEmpty {
            let ms = Double(t[2 * i + 1] - t[2 * i]) / 1e6, key = names.joined(separator: " ")
            total[key, default: (0, 0)].ms += ms
            total[key]!.n += 1
            sum += ms
        }
        for (key, v) in total.sorted(by: { $0.value.ms > $1.value.ms }) {
            print(String(format: "%7.3f ms %3d x %7.1f us  ", v.ms, v.n, v.ms / Double(v.n) * 1e3) + key)
        }
        print(String(format: "%7.3f ms in stages, %.3f ms first start to last end", sum,
                     Double(t[stages.count * 2 - 1] - t[0]) / 1e6))
    }
}
