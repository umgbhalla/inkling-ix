// Compile with the engine Swift sources except main.swift. Run under ixprobe.
// A check of 16 or 29 tokens must match plain single-token picks for every token.
import Foundation
import Metal

@main
struct CheckWidths {
    static func finish(_ cb: MTLCommandBuffer) throws {
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { throw error }
    }

    static func main() throws {
        setbuf(stdout, nil)
        let args = CommandLine.arguments
        precondition(args.count == 3, "usage: check_widths MODEL LIBRARY")
        let start = 8, widths = [16, 29]
        let all = (0..<(start + widths.max()!)).map { (97 + 593 * $0) % VOCAB }
        for width in widths { try compare(args[1], args[2], all, start, width) }
    }

    static func compare(_ model: String, _ library: String, _ all: [Int], _ start: Int, _ width: Int) throws {
        let cap = max(start + width + 8, 64)
        let batch = Engine(model: model, library: library, cap: cap, chunk: max(width, 8))
        let single = Engine(model: model, library: library, cap: cap, chunk: 1)
        for pos in 0..<start {
            for e in [batch, single] {
                e.setToken(all[pos])
                try finish(e.step(pos: pos, head: true))
            }
        }
        let chunk = Array(all[start..<(start + width)])
        try finish(batch.step(pos: start, prompt: chunk[...], heads: width))
        for t in 0..<width {
            single.setToken(chunk[t])
            try finish(single.step(pos: start + t, head: true))
            precondition(batch.finalState(t).elementsEqual(single.finalState(0), by: { $0.bitPattern == $1.bitPattern }),
                         "hidden state differs at \(start + t)")
            let b = batch.generated.contents().load(fromByteOffset: (start + t) * 4, as: UInt32.self)
            let s = single.generated.contents().load(fromByteOffset: (start + t) * 4, as: UInt32.self)
            precondition(b == s, "pick differs at position \(start + t): check \(b), plain \(s)")
        }
        for (name, a, b) in [("keys", batch.keys, single.keys), ("values", batch.values, single.values)] {
            precondition(a.length == b.length && memcmp(a.contents(), b.contents(), a.length) == 0,
                         "\(name) differs after the \(width)-token check")
        }
        precondition(batch.history.length == single.history.length
                     && memcmp(batch.history.contents(), single.history.contents(), batch.history.length) == 0,
                     "history differs after the \(width)-token check")
        precondition(memcmp(batch.token.contents(), single.token.contents(), 4) == 0,
                     "token differs after the \(width)-token check")
        print("Matched \(width)-token check starting at \(start) against plain picks [M]")
    }
}
