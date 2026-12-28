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
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        precondition((3...4).contains(args.count), "usage: attention_grid MODEL LIBRARY [OLD_LIBRARY]")
        let starts = [KVLayout.window - 4, KVLayout.ring - 4, 8192 - 4, 9000]
        let ids = [97, 11, 29, 72, 13, 8, 53, 60, 217, 38, 3, 517, 98]
        try compare(args[1], args[2], ids, starts)
        for n in 6...8 {
            try compare(args[1], args[2], Array(ids.prefix(n)), [KVLayout.ring - 4])
        }
        let long = (0..<128).map { (97 + 593 * $0) % VOCAB }
        try compare(args[1], args[2], long, [KVLayout.ring - 4])
        if args.count == 4 {
            try compare(args[1], args[3], long, [KVLayout.ring - 4], legacy: true)
        }
    }

    static func compare(_ model: String, _ library: String, _ ids: [Int], _ starts: [Int], legacy: Bool = false) throws {
        let cap = starts.last! + ids.count + 1
        let batch = Engine(model: model, library: library, cap: cap, chunk: ids.count)
        let single = Engine(model: model, library: library, cap: cap, chunk: 1)
        precondition(batch.pipes["query_chunk"] != nil && batch.pipes["attention_chunk"] != nil)
        precondition((batch.pipes["attention_chunk_compact"] == nil) == legacy)
        for n in 1...KVLayout.chunk {
            let grid = batch.attentionGrid(n, false)
            if n <= 8, let pipe = batch.pipes["attention_team_local"],
               pipe.threadExecutionWidth == 32, pipe.maxTotalThreadsPerThreadgroup >= 768 {
                precondition(grid.kernel == "attention_team_local" && grid.groups == 8 * n && grid.threads == 768)
            } else if n >= 128 && !legacy {
                precondition(grid.kernel == "attention_chunk_compact" && grid.groups == 8 * n)
            } else {
                precondition(grid.kernel == "attention_chunk" && grid.groups == 24 * n)
            }
        }
        for start in starts {
            try finish(batch.step(pos: start, prompt: ids[...], heads: ids.count))
            for (t, id) in ids.enumerated() {
                single.setToken(id)
                try finish(single.step(pos: start + t, head: true))
                precondition(batch.finalState(t).elementsEqual(single.finalState(0), by: { $0.bitPattern == $1.bitPattern }),
                             "Hidden state differs at position \(start + t) [M]")
            }
            for (name, a, b) in [("keys", batch.keys, single.keys), ("values", batch.values, single.values),
                                 ("token", batch.token, single.token),
                                 ("generated", batch.generated, single.generated)] {
                precondition(a.length == b.length && memcmp(a.contents(), b.contents(), a.length) == 0,
                             "\(name) differs after the chunk at \(start) [M]")
            }
            precondition(batch.history.length == single.history.length)
            if ids.count <= KVLayout.draft {
                precondition(memcmp(batch.history.contents(), single.history.contents(), batch.history.length) == 0,
                             "History differs after the chunk at \(start) [M]")
            } else {
                // saveHistory stores only the final four inputs of a long prompt.
                // In this fresh fixture every other byte must still be zero.
                precondition(starts.count == 1)
                let end = start + ids.count
                checkPromptHistory(batch.history, single.history, end)
                for engine in [batch, single] {
                    engine.setToken(17)
                    try finish(engine.step(pos: end, head: true))
                }
                precondition(batch.finalState(0).elementsEqual(single.finalState(0), by: { $0.bitPattern == $1.bitPattern }))
                precondition(memcmp(batch.generated.contents(), single.generated.contents(), batch.generated.length) == 0)
            }
            print("Matched \(ids.count) positions starting at \(start) [M], \(batch.attentionGrid(ids.count, false).kernel)")
        }
    }

    private static func checkPromptHistory(_ chunk: MTLBuffer, _ serial: MTLBuffer, _ end: Int) {
        let bytes = H * MemoryLayout<Float>.stride
        let ring = KVLayout.past * bytes
        var expected = Data(count: serial.length)
        expected.withUnsafeMutableBytes { dst in
            for stream in stride(from: 0, to: serial.length, by: ring) {
                for t in (end - 4)..<end {
                    let offset = stream + (t % KVLayout.past) * bytes
                    memcpy(dst.baseAddress! + offset, serial.contents() + offset, bytes)
                }
            }
        }
        precondition(expected.withUnsafeBytes { memcmp($0.baseAddress!, chunk.contents(), chunk.length) == 0 },
                     "Prompt convolution history differs at end \(end) [M]")
    }
}
