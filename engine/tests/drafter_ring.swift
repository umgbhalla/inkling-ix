// The drafter must guess the same after a long run of checked guesses as after reading the text as a prompt.
// Compile with Weights, Profile, Table, Engine, Draft and Drafter.swift. Run under ixprobe:
//   drafter_ring MODEL.safetensors IX.metallib DFLASH2.safetensors IDS     at least 1,000 tokens, tables beside the library
// With --skip the ring is not emptied in time, and the test has to fail.
import Foundation
import Metal

var args = Array(CommandLine.arguments.dropFirst())
let skip = args.first == "--skip"
if skip { args.removeFirst() }
let ids = try String(contentsOfFile: args[3], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
let table = URL(fileURLWithPath: args[1]).deletingLastPathComponent().appendingPathComponent("draft_head.bin").path

/// Reads tokens up to `first` as a prompt, then checks the text as guesses, `lead` tokens in the first step and as many as
/// possible after that, and takes the last `tail` tokens one by one.
func guesses(copyFrom first: Int, to n: Int, lead: Int = KVLayout.draft, tail: Int = 0) -> (ids: [Int], confidence: [Float]) {
    let engine = Engine(model: args[0], library: args[1], cap: ids.count + 64, chunk: KVLayout.chunk)
    let drafter = Drafter(path: args[2], rough: table, engine: engine)
    engine.drafter = drafter
    var pos = 0
    while pos < n {
        let copying = pos >= first && pos < n - tail
        let end = copying ? min(pos + (pos == first ? lead : KVLayout.draft), n - tail) : pos < first ? min(pos + KVLayout.chunk, first) : pos + 1
        if copying && !skip { drafter.makeRoom(at: pos) }
        let cb = engine.step(pos: pos, prompt: ids[pos..<end], heads: copying ? end - pos : 1)
        cb.commit()
        cb.waitUntilCompleted()
        if let error = cb.error { fatalError("\(error)") }
        pos = end
    }
    drafter.start(after: ids[n], at: n)
    let d = drafter.finish()
    return (d.ids, d.confidence)
}

var bad = 0
// 713: 483 unread tokens, a full step of 29 fills the ring, then a single step stores one more.
for (n, lead, tail) in [(700, KVLayout.draft, 0), (713, 19, 1), (900, KVLayout.draft, 0), (999, KVLayout.draft, 0)] {
    let long = guesses(copyFrom: 200, to: n, lead: lead, tail: tail), plain = guesses(copyFrom: n, to: n)
    let same = long.ids == plain.ids && long.confidence.map(\.bitPattern) == plain.confidence.map(\.bitPattern)
    print("\(n) tokens, \(n - 200 - tail) of them checked as guesses: \(same ? "same guesses and confidence" : "DIFFERENT GUESSES OR CONFIDENCE") \(long.ids) \(plain.ids)")
    if !same { bad += 1 }
}
exit(bad == 0 ? 0 : 1)
