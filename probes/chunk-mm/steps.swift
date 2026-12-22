// Whole-engine step costs. Compile with Weights.swift, Engine.swift, Profile.swift and Draft.swift.
// Add a second library for paired comparisons. Put the same head table beside both libraries.
import Foundation
import Metal

private func fail(_ text: String) -> Never {
    FileHandle.standardError.write(Data((text + "\n").utf8))
    exit(1)
}

private func median(_ values: [Double]) -> Double {
    let s = values.sorted(), i = s.count / 2
    return (s[i] + s[s.count - 1 - i]) / 2
}

private func compare(_ a: Engine, _ b: Engine, at position: Int) {
    let pairs = [("keys", a.keys, b.keys), ("values", a.values, b.values), ("history", a.history, b.history),
                 ("scratch", a.scratch, b.scratch), ("generated", a.generated, b.generated), ("token", a.token, b.token)]
    for (name, left, right) in pairs {
        if left.length != right.length || memcmp(left.contents(), right.contents(), left.length) != 0 {
            fail("\(name) differs at step starting at position \(position) [M]")
        }
    }
}

@main
struct Steps {
    static func main() throws {
        let args = CommandLine.arguments
        guard (5...6).contains(args.count), let width = Int(args[3]), (1...8).contains(width) else {
            fail("usage: steps MODEL IDS WIDTH FIRST.metallib [SECOND.metallib]")
        }
        let text = try String(contentsOfFile: args[2], encoding: .utf8)
        let ids = text.split(whereSeparator: \.isWhitespace).map { field -> Int in
            guard let id = Int(field), (0..<VOCAB).contains(id) else { fail("Invalid input token.") }
            return id
        }
        // Use only full chunks. A short tail selects a different kernel.
        let count = ids.count / width
        guard count >= 4 else { fail("Need at least four complete chunks.") }
        let engines = args[4...].map { Engine(model: args[1], library: $0, cap: max(ids.count, 64), chunk: width) }
        let paired = engines.count == 2, head = engines[0].headAvailable
        guard engines.allSatisfy({ $0.chunk == width && $0.headAvailable == head }) else {
            fail("The engines must use the requested width and matching head settings.")
        }
        if ids.count % width != 0 { print("Skipping \(ids.count % width) tail tokens [M].") }
        var gpu = [[Double]](repeating: [], count: engines.count), wall = gpu
        // Use disjoint model states. Alternate the order of dispatch for each pair.
        for step in 0..<count {
            let start = step * width, prompt = ids[start..<(start + width)]
            let order = paired ? [step % 2, 1 - step % 2] : [0]
            for i in order {
                let t0 = ProcessInfo.processInfo.systemUptime
                let cmd = engines[i].step(pos: start, prompt: prompt, heads: width)
                cmd.commit()
                cmd.waitUntilCompleted()
                let elapsed = ProcessInfo.processInfo.systemUptime - t0
                if let error = cmd.error { throw error }
                if step >= 2 {
                    gpu[i].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
                    wall[i].append(elapsed * 1000)
                }
            }
            if paired { compare(engines[0], engines[1], at: start) }
        }
        if paired {
            print("Matched \(count) chunks of \(width) \(width == 1 ? "token" : "tokens"), \(gpu[0].count) timed pairs [M], head table \(head)")
        } else {
            print("Measured \(gpu[0].count) steps at width \(width) [M], head table \(head)")
        }
        for i in engines.indices {
            let label = i == 0 ? "first" : "second"
            print(String(format: "%@ median GPU %.3f ms, wall %.3f ms [M]", label, median(gpu[i]), median(wall[i])))
            print("GPU ms [M]", gpu[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
            print("Wall ms [M]", wall[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
        }
        guard paired else { return }
        let delta = zip(gpu[1], gpu[0]).map { $0 - $1 }
        print(String(format: "Median GPU change, second minus first %+.3f ms [M]", median(delta)))
    }
}
