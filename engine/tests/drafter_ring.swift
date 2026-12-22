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

func guesses(copyFrom first: Int, to n: Int) -> (ids: [Int], confidence: [Float]) {
    let engine = Engine(model: args[0], library: args[1], cap: ids.count + 64, chunk: KVLayout.chunk)
    let drafter = Drafter(path: args[2], rough: table, engine: engine)
    engine.drafter = drafter
    var pos = 0
    while pos < n {
        let copying = pos >= first, end = min(copying ? pos + KVLayout.draft : min(pos + KVLayout.chunk, first), n)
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
for n in [700, 900, 999] {
    let long = guesses(copyFrom: 200, to: n), plain = guesses(copyFrom: n, to: n)
    let same = long.ids == plain.ids && long.confidence.map(\.bitPattern) == plain.confidence.map(\.bitPattern)
    print("\(n) tokens, \(n - 200) of them checked as guesses: \(same ? "same guesses and confidence" : "DIFFERENT GUESSES OR CONFIDENCE") \(long.ids) \(plain.ids)")
    if !same { bad += 1 }
}
exit(bad == 0 ? 0 : 1)
