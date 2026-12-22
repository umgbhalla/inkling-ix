// Compile with the engine Swift sources except main.swift. Run under ixprobe.
// Compare a chunk with individual steps at synthetic absolute positions.
// Both engines start with the same zero-filled gaps in their caches.
import Foundation
import Metal

@main
struct AttentionGrid {
    static func finish(_ cb: MTLCommandBuffer) throws {
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    static func main() throws {
        let args = CommandLine.arguments
        precondition(args.count == 3, "usage: attention_grid MODEL LIBRARY")
        let starts = [KVLayout.window - 4, KVLayout.ring - 4, 8192 - 4, 9000]
        let ids = [97, 11, 29, 72, 13, 8, 53, 60, 217, 38, 3, 517, 98]
        let cap = starts.last! + ids.count
        let batch = Engine(model: args[1], library: args[2], cap: cap, chunk: ids.count)
        let single = Engine(model: args[1], library: args[2], cap: cap, chunk: 1)
        precondition(batch.pipes["query_chunk"] != nil && batch.pipes["attention_chunk"] != nil)
        for start in starts {
            try finish(batch.step(pos: start, prompt: ids[...], heads: ids.count))
            for (t, id) in ids.enumerated() {
                single.setToken(id)
                try finish(single.step(pos: start + t, head: true))
                precondition(batch.finalState(t).elementsEqual(single.finalState(0), by: { $0.bitPattern == $1.bitPattern }),
                             "Hidden state differs at position \(start + t) [M]")
            }
            for (name, a, b) in [("keys", batch.keys, single.keys), ("values", batch.values, single.values),
                                 ("history", batch.history, single.history), ("token", batch.token, single.token),
                                 ("generated", batch.generated, single.generated)] {
                precondition(a.length == b.length && memcmp(a.contents(), b.contents(), a.length) == 0,
                             "\(name) differs after the chunk at \(start) [M]")
            }
            print("Matched \(ids.count) positions starting at \(start) [M]")
        }
    }
}
