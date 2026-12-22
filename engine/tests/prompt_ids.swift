// Compile with the engine Swift sources except main.swift. Run via ixprobe.
// A cached neural step can survive a rejected copy and a new set of predictions.
import Foundation
import Metal

@main
struct PromptIDs {
    static func finish(_ command: MTLCommandBuffer) throws {
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
    }

    static func compare(_ a: Engine, _ b: Engine) {
        for (name, x, y) in [("keys", a.keys, b.keys), ("values", a.values, b.values),
                             ("history", a.history, b.history), ("token", a.token, b.token),
                             ("generated", a.generated, b.generated)] {
            guard x.length == y.length && memcmp(x.contents(), y.contents(), x.length) == 0 else {
                FileHandle.standardError.write(Data("Prepared step changed \(name).\n".utf8))
                exit(1)
            }
        }
    }

    static func main() throws {
        let args = CommandLine.arguments
        precondition(args.count == 3, "usage: prompt_ids MODEL LIBRARY")
        func engine() -> Engine { Engine(model: args[1], library: args[2], cap: 64, chunk: KVLayout.draft) }
        let cached = engine(), direct = engine()
        let prefix = Array(0...7) + [9, 10] + Array(0...6)
        for e in [cached, direct] {
            try finish(e.step(pos: 0, prompt: prefix[...], heads: 1))
        }

        // Of eight predictions for the next position, retain the oldest.
        let pos = prefix.count + 1
        let predictions = [2, 3, 4, 5, 6, 7, 8, 1].map { cached.prepare(pos: pos, count: $0) }
        // A copy step advances input storage but only its first position survives.
        for e in [cached, direct] {
            try finish(e.step(pos: prefix.count, prompt: [7, 9, 10, 0], heads: 4))
        }
        let input = [99, 8]
        let pending = predictions[0].fill(input)
        // Hold submission until every later input has been filled. This makes
        // the slow-reader case deterministic without stalling the GPU.
        let next = (1...8).map { n in
            cached.prepare(pos: pos + 1, count: n).fill(Array(repeating: 40 + n, count: n))
        }
        try finish(pending)
        try finish(direct.step(pos: pos, prompt: input[...], heads: input.count))
        compare(cached, direct)

        // A second cached command must also keep its own IDs.
        try finish(next[0])
        try finish(direct.step(pos: pos + 1, prompt: [41], heads: 1))
        compare(cached, direct)
        print("Cached and direct verification matched after a copy and two sets of predictions.")
    }
}
