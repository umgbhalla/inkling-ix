// Several texts at once: every step makes one token for each text. Each comes out as if it ran alone.
import Foundation
import Metal

/// LIST names one ids file per line. At most IX_LANES texts run at a time; the next one takes the place of one that ends.
func together(model: String, library: String, list: String, count: Int) {
    guard let names = try? String(contentsOfFile: list, encoding: .utf8) else { fail("cannot read \(list)") }
    let texts = names.split(whereSeparator: \.isNewline).map { name -> [Int] in
        guard let words = try? String(contentsOfFile: String(name), encoding: .utf8) else { fail("cannot read \(name)") }
        let ids = words.split(whereSeparator: \.isWhitespace).map { Int($0) ?? -1 }
        guard !ids.isEmpty, ids.allSatisfy({ (0..<VOCAB).contains($0) }) else { fail("bad token ids in \(name)") }
        return ids
    }
    guard !texts.isEmpty else { fail("no texts in \(list)") }
    let longest = texts.map(\.count).max()!
    guard count - 1 <= contextLimit - longest else { fail("sequence exceeds \(contextLimit) positions") }
    let cap = max(longest + count - 1, 64)
    // Long texts need large caches. Fewer places give the same tokens.
    let fitting = max(1, 12 << 30 / (2 * KVLayout(cap: cap).bytes))
    let wanted = Int(ProcessInfo.processInfo.environment["IX_LANES"] ?? "") ?? 8
    var lanes = min(max(wanted, 1), 8, texts.count, fitting)
    let engine = Engine(model: model, library: library, cap: cap, chunk: KVLayout.chunk, lanes: lanes)
    lanes = min(lanes, engine.chunk)  // a small scratch fallback can set chunk to 1
    let log = engine.generated.contents().bindMemory(to: UInt32.self, capacity: engine.cap * lanes)
    var out = [[UInt32]](repeating: [], count: texts.count), waiting = 0
    var live: [(text: Int, lane: Int, pos: Int)] = [], running: [MTLCommandBuffer] = []
    func submit(_ cb: MTLCommandBuffer) {
        cb.commit()
        running.append(cb)
        if running.count > 2 { finish(running.removeFirst()) }
    }
    func drain() { while !running.isEmpty { finish(running.removeFirst()) } }
    func now() -> Double { ProcessInfo.processInfo.systemUptime }
    var reading = 0.0, writing = 0.0, steps = 0
    func admit(_ lane: Int) {
        guard waiting < texts.count else { return }
        let ids = texts[waiting], t = now()
        submit(engine.clear(lane: lane))
        engine.lane = lane
        for pos in stride(from: 0, to: ids.count, by: engine.chunk) {
            let end = min(pos + engine.chunk, ids.count)
            submit(engine.step(pos: pos, prompt: ids[pos..<end], heads: end == ids.count ? 1 : 0, reading: true))
        }
        drain()
        reading += now() - t
        live.append((waiting, lane, ids.count))
        waiting += 1
    }
    /// Collect the texts that have all their tokens and give their lanes to the next ones.
    func collect() {
        func done(_ x: (text: Int, lane: Int, pos: Int)) -> Bool { x.pos == texts[x.text].count + count - 1 }
        while let i = live.firstIndex(where: done) {
            drain()
            let x = live.remove(at: i), start = x.lane * engine.cap + texts[x.text].count - 1
            out[x.text] = (0..<count).map { log[start + $0] }
            admit(x.lane)
        }
    }
    for lane in 0..<lanes { admit(lane) }
    collect()
    while !live.isEmpty {
        let t = now(), before = reading
        submit(engine.step(together: live.map { ($0.lane, $0.pos) }))
        steps += 1
        for i in live.indices { live[i].pos += 1 }
        collect()
        writing += now() - t - (reading - before)
    }
    for ids in out { print(ids.map(String.init).joined(separator: " ")) }
    let made = texts.count * (count - 1)
    guard made > 0 else { return }
    FileHandle.standardError.write(Data(String(format: "%d texts, %d at once | prompts %d tokens in %.2f s | wrote %d tokens in %.2f s: %.1f tok/s in total, %.1f per text, %.2f ms per step\n",
        texts.count, lanes, texts.map(\.count).reduce(0, +), reading, made, writing, Double(made) / writing,
        Double(steps) / writing, writing / Double(max(steps, 1)) * 1e3).utf8))
}
