// Paired whole-engine step check. Compile with Weights.swift, Engine.swift and Profile.swift.
// Pass MODEL IDS WIDTH FIRST.metallib SECOND.metallib. Put the same head table beside both libraries.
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
        guard args.count == 6, let width = Int(args[3]), (2...8).contains(width) else {
            fail("usage: steps MODEL IDS WIDTH FIRST.metallib SECOND.metallib")
        }
        let text = try String(contentsOfFile: args[2], encoding: .utf8)
        let ids = text.split(whereSeparator: \.isWhitespace).map { field -> Int in
            guard let id = Int(field), (0..<VOCAB).contains(id) else { fail("Invalid input token.") }
            return id
        }
        // Use only full chunks. A short tail selects a different kernel.
        let count = ids.count / width
        guard count >= 4 else { fail("Need at least four complete chunks.") }
        let engines = args[4...5].map { Engine(model: args[1], library: $0, cap: max(ids.count, 64), chunk: width) }
        guard engines.allSatisfy({ $0.chunk == width }), engines[0].headAvailable == engines[1].headAvailable else {
            fail("The engines must use the requested width and matching head settings.")
        }
        if ids.count % width != 0 { print("Skipping \(ids.count % width) tail tokens [M].") }
        var gpu = [[Double]](repeating: [], count: 2), wall = gpu
        // Use disjoint model states. Alternate the order of dispatch for each pair.
        for step in 0..<count {
            let start = step * width, prompt = ids[start..<(start + width)]
            for i in [step % 2, 1 - step % 2] {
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
            compare(engines[0], engines[1], at: start)
        }
        print("Matched \(count) chunks of \(width) tokens, \(gpu[0].count) timed pairs [M], head table \(engines[0].headAvailable)")
        for (i, label) in ["first", "second"].enumerated() {
            print(String(format: "%@ median GPU %.3f ms, wall %.3f ms [M]", label, median(gpu[i]), median(wall[i])))
            print("GPU ms [M]", gpu[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
        }
        let delta = zip(gpu[1], gpu[0]).map { $0 - $1 }
        print(String(format: "Median GPU change, second minus first %+.3f ms [M]", median(delta)))
    }
}
