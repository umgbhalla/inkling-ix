import Foundation
import Metal

func fail(_ message: String) -> Never { print(message); exit(1) }

// Split only when the pipeline changes, in addition to the normal stage
// boundaries. Do not put an encoder boundary between every token.
final class Profile {
    static let span = 65536
    let plans: MTLBuffer
    // Each encoder needs two timestamps. A sample buffer holds at most 32 KiB.
    private let perPage = 2048
    private let device: MTLDevice
    private var counters: [MTLCounterSampleBuffer] = []
    private var names: [String] = []
    var visit = 0
    var current: String? { names.last.flatMap { $0.isEmpty ? nil : $0 } }

    init(_ device: MTLDevice) {
        self.device = device
        plans = device.makeBuffer(length: Self.span * 48, options: .storageModeShared)!
    }

    private func addPage() {
        let d = MTLCounterSampleBufferDescriptor()
        guard let set = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue })
            else { fail("missing GPU timestamps") }
        d.counterSet = set
        d.sampleCount = 2 * perPage
        d.storageMode = .shared
        do { counters.append(try device.makeCounterSampleBuffer(descriptor: d)) }
        catch { fail("cannot allocate timestamp buffer: \(error)") }
    }

    func nextStage(_ pass: MTLComputePassDescriptor) {
        let offset = names.count % perPage
        if offset == 0 { addPage() }
        let a = pass.sampleBufferAttachments[0]!
        a.sampleBuffer = counters[names.count / perPage]
        a.startOfEncoderSampleIndex = offset * 2
        a.endOfEncoderSampleIndex = offset * 2 + 1
        names.append("")
    }

    func add(_ name: String) {
        precondition(current == nil || current == name)
        names[names.count-1] = name
    }

    func report(_ pos: Int) {
        var t: [UInt64] = []
        for (page, buffer) in counters.enumerated() {
            let count = 2 * min(perPage, names.count - page * perPage)
            guard let data = try? buffer.resolveCounterRange(0..<count), data.count == count * 8
                else { fail("counter resolution failed") }
            data.withUnsafeBytes { t.append(contentsOf: $0.bindMemory(to: UInt64.self)) }
        }
        var totals: [String: Double] = [:]
        for (i, name) in names.enumerated() where !name.isEmpty {
            let start = t[2*i], end = t[2*i+1]
            guard end >= start, end < UInt64.max, start > 0 else { fail("invalid counter \(i) \(name)") }
            totals[name, default: 0] += Double(end - start) / 1e6
        }
        for name in totals.keys.sorted() { print("TIME \(pos) \(name) \(totals[name]!)") }
        for v in 0..<48 {
            let p = plans.contents().advanced(by: v * Self.span).assumingMemoryBound(to: UInt32.self)
            var seen = Set<UInt32>(), stats: [Int] = []
            for (i, width) in [16,8,4,2].enumerated() {
                let count = Int(p[i*3+1])
                guard count <= (i == 0 ? 184 : 128) else { fail("bad tile count") }
                var inputs = Set<UInt32>(), users = 0
                for j in 0..<count {
                    let tile = 64 + ((i+3)%4 * 128 + j) * 18
                    let n = Int(p[tile + 1])
                    guard n > 0 && n <= width && p[tile] < 128 else { fail("bad tile") }
                    for k in 0..<n {
                        let item = p[tile + 2 + k]
                        guard item < 2048 && seen.insert(item).inserted else { fail("bad route") }
                        inputs.insert(item / 8)
                    }
                    users += n
                }
                stats += [count, users, inputs.count]
            }
            guard seen.count == 2048 else { fail("incomplete routing at \(v)") }
            print("PLAN \(pos) \(v) " + stats.map(String.init).joined(separator: " "))
        }
    }
}

let args = CommandLine.arguments
guard args.count == 4 else { fail("usage: cost MODEL LIB IDS") }
let ids = try String(contentsOfFile: args[3], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
guard ids.count == 10000 else { fail("expected 10000 prompt IDs") }
let engine = Engine(model: args[1], library: args[2], cap: 11000, chunk: 256, sampling: nil)
guard engine.chunk == 256 else { fail("unexpected chunk size") }
var busy = 0.0, maxBurst = 0.0
func read(_ pos: Int) -> Double {
    if busy >= 0.90 {
        Thread.sleep(forTimeInterval: 3)
        busy = 0
    }
    let cb = engine.step(pos: pos, prompt: ids[pos..<pos+256], heads: 0, reading: true)
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { fail("GPU error \(error)") }
    let elapsed = cb.gpuEndTime - cb.gpuStartTime
    busy += elapsed
    maxBurst = max(maxBurst, busy)
    guard elapsed > 0 && busy < 2 else { fail("burst guard") }
    return elapsed * 1000
}

for pos in stride(from: 0, through: 9728, by: 256) {
    autoreleasepool {
        guard [0,4608,9728].contains(pos) else { _ = read(pos); return }
        // A full step rewrites its own KV rows. The local ring fits the
        // entire window and new step. Restore short convolution history.
        let h = engine.history
        let before = Data(bytes: h.contents(), count: h.length)
        let normal = read(pos)
        let after = Data(bytes: h.contents(), count: h.length)
        before.copyBytes(to: h.contents().assumingMemoryBound(to: UInt8.self), count: h.length)
        let profile = Profile(engine.device)
        engine.profile = profile
        let split = read(pos)
        engine.profile = nil
        guard after == Data(bytes: h.contents(), count: h.length) else { fail("profile changed history") }
        print("STEP \(pos) \(normal) \(split)")
        profile.report(pos)
    }
}
print("[M] max_burst_s=\(maxBurst)")
