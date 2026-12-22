// Compile with Weights.swift, Engine.swift, Profile.swift, Draft.swift and Drafter.swift.
// Compare encoding only. Use steps.swift separately to verify the results of submitted work.
import Darwin
import Foundation
import Metal

private func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}

private func median(_ samples: [Double]) -> Double {
    let sorted = samples.sorted(), i = samples.count / 2
    return (sorted[i] + sorted[sorted.count - i - 1]) / 2
}

private func report(_ name: String, _ samples: [[Double]]) {
    let delta = zip(samples[1], samples[0]).map { $0 - $1 }
    print(String(format: "%@ ms, first %.3f, second %.3f, paired change %+.3f [M]",
                 name, median(samples[0]), median(samples[1]), median(delta)))
}

@main
struct Encode {
    static func main() throws {
        let args = CommandLine.arguments
        guard args.count >= 7, let pairs = Int(args[5]), pairs > 0, pairs <= Int.max - 2 else {
            fail("usage: encode MODEL IDS FIRST.metallib SECOND.metallib PAIRS WIDTH ...")
        }
        let widths = args[6...].map { field -> Int in
            guard let width = Int(field), (1...KVLayout.chunk).contains(width) else { fail("Invalid width.") }
            return width
        }
        let text = try String(contentsOfFile: args[2], encoding: .utf8)
        let ids = text.split(whereSeparator: \.isWhitespace).map { field -> Int in
            guard let id = Int(field), (0..<VOCAB).contains(id) else { fail("Invalid token.") }
            return id
        }
        guard let chunk = widths.max(), chunk <= ids.count else { fail("Need a full chunk at each width.") }
        let engines = args[3...4].map { Engine(model: args[1], library: $0, cap: max(ids.count, 64), chunk: chunk) }
        guard engines.allSatisfy({ $0.chunk == chunk && $0.headAvailable == engines[0].headAvailable }) else {
            fail("The engines must support every width and use matching head settings.")
        }

        for width in widths {
            let heads = width <= KVLayout.draft ? width : 0
            var cpu = [[Double]](repeating: [], count: 2), elapsed = cpu
            var pos = 0
            for i in 0..<(pairs + 2) {
                let prompt = ids[pos..<(pos + width)]
                for j in [i % 2, 1 - i % 2] {
                    // Drop temporary objects from unsubmitted commands between samples.
                    autoreleasepool {
                        let start = ProcessInfo.processInfo.systemUptime
                        let initial = clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID)
                        let cmd = engines[j].step(pos: pos, prompt: prompt, heads: heads)
                        let dt = Double(clock_gettime_nsec_np(CLOCK_THREAD_CPUTIME_ID) - initial) / 1e6
                        let wall = (ProcessInfo.processInfo.systemUptime - start) * 1000
                        precondition(cmd.status == .notEnqueued)
                        if i >= 2 {
                            cpu[j].append(dt)
                            elapsed[j].append(wall)
                        }
                    }
                }
                pos = (pos + width) % (ids.count - width + 1)
            }
            print("Width \(width), output heads \(heads), timed pairs \(pairs) [M], no submission")
            report("Thread CPU", cpu)
            report("Elapsed", elapsed)
        }
    }
}
