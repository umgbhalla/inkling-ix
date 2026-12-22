// Whole-engine step costs. Compile with Weights.swift, Engine.swift, Profile.swift, Draft.swift and Drafter.swift.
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
        var args = CommandLine.arguments
        let prefill = args.dropFirst().first == "--prompt"
        if prefill { args.remove(at: 1) }
        let limit = prefill ? KVLayout.chunk : KVLayout.draft
        guard (5...6).contains(args.count), let width = Int(args[3]), (1...limit).contains(width) else {
            fail("usage: steps [--prompt] MODEL IDS WIDTH FIRST.metallib [SECOND.metallib]")
        }
        let text = try String(contentsOfFile: args[2], encoding: .utf8)
        let ids = text.split(whereSeparator: \.isWhitespace).map { field -> Int in
            guard let id = Int(field), (0..<VOCAB).contains(id) else { fail("Invalid input token.") }
            return id
        }
        // Verification uses full steps with every head active. For a prompt,
        // also check the tail and request a pick only at the last position.
        let full = ids.count / width, tail = ids.count % width
        guard full >= 4 else { fail("Need at least four complete chunks.") }
        let count = full + (prefill && tail > 0 ? 1 : 0)
        let engines = args[4...].map { Engine(model: args[1], library: $0, cap: max(ids.count, 64), chunk: width) }
        let paired = engines.count == 2, head = engines[0].headAvailable
        guard engines.allSatisfy({ $0.chunk == width && $0.headAvailable == head }) else {
            fail("The engines must use the requested width and matching head settings.")
        }
        if !prefill && tail > 0 { print("Skipping \(tail) tail tokens [M].") }
        var gpu = [[Double]](repeating: [], count: engines.count), wall = gpu, encode = gpu
        // Use disjoint model states. Alternate the order of dispatch for each pair.
        for step in 0..<count {
            let start = step * width, end = min(start + width, ids.count)
            let prompt = ids[start..<end], final = end == ids.count
            let heads = prefill ? (final ? 1 : 0) : width
            // The last prompt chunk runs a different set of kernels, even
            // when it fills the tile. Compare its state but omit its time.
            let timed = step >= 2 && !(prefill && final)
            let order = paired ? [step % 2, 1 - step % 2] : [0]
            for i in order {
                let t0 = ProcessInfo.processInfo.systemUptime
                let cmd = engines[i].step(pos: start, prompt: prompt, heads: heads)
                let encoded = ProcessInfo.processInfo.systemUptime - t0
                cmd.commit()
                cmd.waitUntilCompleted()
                let elapsed = ProcessInfo.processInfo.systemUptime - t0
                if let error = cmd.error { throw error }
                if timed {
                    encode[i].append(encoded * 1000)
                    gpu[i].append((cmd.gpuEndTime - cmd.gpuStartTime) * 1000)
                    wall[i].append(elapsed * 1000)
                }
            }
            if paired { compare(engines[0], engines[1], at: start) }
        }
        if prefill {
            let label = paired ? "Matched" : "Ran"
            print("\(label) \(ids.count) prompt tokens in \(count) chunks, width \(width), tail \(tail) [M]")
            print("Full chunks timed without the final head = \(gpu[0].count) [M], head table \(head)")
        } else if paired {
            print("Matched \(count) chunks of \(width) \(width == 1 ? "token" : "tokens"), \(gpu[0].count) timed pairs [M], head table \(head)")
        } else {
            print("Measured \(gpu[0].count) steps at width \(width) [M], head table \(head)")
        }
        for i in engines.indices {
            let label = i == 0 ? "first" : "second"
            print(String(format: "%@ median GPU %.3f ms, wall %.3f ms [M]", label, median(gpu[i]), median(wall[i])))
            print(String(format: "%@ median encode %.3f ms [M]", label, median(encode[i])))
            print("Encode ms [M]", encode[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
            print("GPU ms [M]", gpu[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
            print("Wall ms [M]", wall[i].map { String(format: "%.3f", $0) }.joined(separator: " "))
        }
        guard paired else { return }
        for (label, samples) in [("encode", encode), ("wall", wall), ("GPU", gpu)] {
            let delta = zip(samples[1], samples[0]).map { $0 - $1 }
            print(String(format: "Median %@ change, second minus first %+.3f ms [M]", label, median(delta)))
        }
    }
}
