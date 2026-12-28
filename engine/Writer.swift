// Reads new tokens and writes the answer, on caches that stay between calls. Used by generate and chat.
// Proof of the drafting loop: lean/spec/IxSpec/DraftLoop.lean. Of a second turn: Turns.lean.
import Foundation
import Metal

final class Writer {
    enum End: String { case stop, count }
    let engine: Engine
    /// Most prompt tokens per step.
    let chunk: Int
    let drafting: Bool
    /// The answer ends right after this token.
    let stop: Int?
    /// The whole text. After an answer, the rows of all tokens but the last are in the caches.
    private(set) var text = CopyDraft()
    /// Time the second prompt chunk.
    var profiling = false
    private var pace = DraftPace()
    private let ids: UnsafeMutablePointer<UInt32>
    // One step is encoded while another runs.
    private var running: [MTLCommandBuffer] = []
    /// Steps encoded before their token ids are known.
    private var encoded: [(pos: Int, guesses: Int, step: Engine.PreparedStep)] = []
    /// Position-free checks for guess counts 1...7, refilled while a check runs.
    private var pool: [Int: Engine.PreparedStep] = [:]
    private var poolSampling: (seed: UInt32, invT: Float)?
    /// Single steps are submitted up to this position.
    private var issued = 0
    private var gpu = 0.0, copied = (steps: 0, guessed: 0, kept: 0)
    private var neural = (steps: 0, guessed: 0, kept: 0, prepared: 0, ms: 0.0)
    private let countHeads = ProcessInfo.processInfo.environment["IX_HEADCOUNT"] == "1"
    private var headCounts: [Int] = []

    init(_ engine: Engine, chunk: Int, drafting: Bool, stop: Int?) {
        (self.engine, self.chunk, self.drafting, self.stop) = (engine, chunk, drafting, stop)
        ids = engine.generated.contents().bindMemory(to: UInt32.self, capacity: engine.cap)
        if let drafter = engine.drafter { pace.right = drafter.shape.right }
    }

    private func now() -> Double { ProcessInfo.processInfo.systemUptime * 1e3 }
    private func retire() { let cb = running.removeFirst(); finish(cb); gpu += cb.gpuEndTime - cb.gpuStartTime }
    private func submit(_ cb: MTLCommandBuffer) { cb.commit(); running.append(cb) }

    /// Forget the text.
    func reset() {
        text = CopyDraft()
        encoded = []
        syncPoolSampling()
        engine.drafter?.catchUp(to: 0)
        submit(engine.clear(lane: 0))
        retire()
    }

    /// Add tokens to the text and run them. The last token of an answer may have run or not: it runs again, as the first.
    /// Without new tokens the answer goes on where it was cut.
    func read(_ new: [Int]) {
        let from = max(text.tokens.count - 1, 0), input = text.tokens[from...] + new, end = from + input.count
        precondition(running.isEmpty && encoded.isEmpty && !input.isEmpty && end <= engine.cap)
        for id in new { text.append(id) }
        if !new.isEmpty { text.prompt = end }
        // Its features live in a short ring, which the steps below fill again.
        if let cb = engine.drafter?.catchUp(to: from) { running.append(cb); retire() }
        // IX_REST=s: for measurements, one step at a time and s seconds of rest after each second of GPU work.
        let rest = ProcessInfo.processInfo.environment["IX_REST"].flatMap(Double.init)
        var busy = 0.0
        for pos in stride(from: from, to: end, by: chunk) {
            let next = min(pos + chunk, end)
            if profiling && pos == from + chunk { engine.profile = Profile(engine.device) }
            let cb = engine.step(pos: pos, prompt: text.tokens[pos..<next], heads: next == end ? 1 : 0, reading: true)
            submit(cb)
            if running.count == 2 || profiling { retire() }
            if let rest {
                while !running.isEmpty { retire() }
                let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
                busy += ms
                print(String(format: "read %d to %d: %.1f ms GPU", pos, next, ms))
                if busy >= 1000, next < end { Thread.sleep(forTimeInterval: rest); busy = 0 }
            }
            if let p = engine.profile {
                print("prompt chunk of \(next - pos) tokens")
                p.report()
                engine.profile = nil
            }
        }
        if drafting, engine.drafter != nil, let cb = running.last { fillPool(while: cb) }
        while !running.isEmpty { retire() }
    }

    /// Wait for a step that checked guesses. Keep those equal to the engine's own picks, plus the pick after them.
    private func check(_ cb: MTLCommandBuffer, _ guesses: [Int], _ prepared: Engine.PreparedStep? = nil,
                       collectHeads: Bool = false, meanwhile: () -> Void = {}) -> Int {
        let pos = text.tokens.count - 1
        submit(cb)
        meanwhile()
        retire()
        prepared?.copyPicks(to: engine.generated, at: pos)
        if collectHeads && countHeads,
           let counts = engine.headCandidateCounts(guesses.count + 1) {
            headCounts.append(contentsOf: counts)
        }
        text.append(Int(ids[pos]))
        var n = 0
        while n < guesses.count, guesses[n] == Int(ids[pos + n]) {
            n += 1
            text.append(Int(ids[pos + n]))
        }
        issued = text.tokens.count - 1
        engine.setToken(text.tokens[issued])
        return n
    }
    private func encodeAhead(_ pos: Int, _ guesses: Int) {
        let t = now()
        encoded.append((pos, guesses, engine.prepare(pos: pos, count: guesses + 1)))
        pace.encode += 0.1 * (now() - t - pace.encode)
    }
    private func samplingKey() -> (seed: UInt32, invT: Float)? {
        guard let s = engine.sampling else { return nil }
        return (s.seed, s.invT)
    }
    private func syncPoolSampling() {
        let key = samplingKey()
        let same: Bool
        switch (poolSampling, key) {
        case (nil, nil): same = true
        case let (a?, b?): same = a.seed == b.seed && a.invT == b.invT
        default: same = false
        }
        if !same {
            pool = [:]
            poolSampling = key
        }
    }
    private func fillPool(while cb: MTLCommandBuffer? = nil, limit: Int = 7) {
        guard engine.supportsPositionFree else { return }
        syncPoolSampling()
        var made = 0
        for k in [7, 3, 5, 2, 1, 6, 4] where pool[k] == nil {
            if let cb, cb.status == .completed { break }
            let t = now()
            if let step = engine.prepareAnyPosition(count: k + 1) {
                pool[k] = step
                pace.encode += 0.1 * (now() - t - pace.encode)
                made += 1
            }
            if made >= limit { break }
        }
    }
    private func refillPool(_ k: Int) {
        guard k >= 1, k <= 7, engine.supportsPositionFree else { return }
        pool.removeValue(forKey: k)
        let t = now()
        if let step = engine.prepareAnyPosition(count: k + 1) {
            pool[k] = step
            pace.encode += 0.1 * (now() - t - pace.encode)
        }
    }

    /// Write at most `count` tokens after a read. `emit` gets them as soon as they are final.
    func write(_ count: Int, emit: (ArraySlice<Int>) -> Void = { _ in }) -> End {
        (gpu, copied, neural) = (0, (0, 0, 0), (0, 0, 0, 0, 0))
        headCounts = []
        let start = text.tokens.count, total = start + count
        var end = total, looked = start
        /// Pass on the new tokens, up to the stop token.
        func stopped() -> Bool {
            let first = looked
            while looked < text.tokens.count {
                looked += 1
                if text.tokens[looked - 1] == stop { end = looked; break }
            }
            if first < looked { emit(text.tokens[first..<looked]) }
            return end == looked && looked > start && text.tokens[looked - 1] == stop
        }
        // The GPU feeds itself the next token.
        issued = start
        text.append(Int(ids[start - 1]))
        var clock = now(), done = stopped()
        while text.tokens.count < total, !done {
            let pos = text.tokens.count - 1, limit = min(total - text.tokens.count, engine.chunk) - 1
            let copies = drafting ? text.guesses(limit: limit) : []
            let neurally = copies.isEmpty && engine.drafter != nil && pace.rest == 0 && limit >= 7
            if (neurally || !copies.isEmpty) && !running.isEmpty {  // finish what is under way, then look again
                retire()
                text.append(Int(ids[text.tokens.count - 1]))
            } else if !copies.isEmpty {
                let input = [text.tokens[pos]] + copies
                if let room = engine.drafter?.makeRoom(at: pos) { running.append(room); retire() }
                let n = check(engine.step(pos: pos, prompt: input[...], heads: input.count), copies)
                copied = (copied.steps + 1, copied.guessed + copies.count, copied.kept + n)
            } else if neurally, let drafter = engine.drafter {
                let anchor = text.tokens[pos], t = now()
                if !drafter.commitPending(after: anchor, at: pos) {
                    drafter.discardPending()
                    drafter.start(after: anchor, at: pos)
                }
                if !encoded.contains(where: { $0.pos == pos && $0.guesses == 0 }) { encodeAhead(pos, 0) }
                let d = drafter.finish()
                gpu += d.gpu
                syncPoolSampling()
                var ready = Set(pool.keys)
                for e in encoded where e.pos == pos { ready.insert(e.guesses) }
                let k = pace.choose(d.confidence, limit: limit, ready: ready), guesses = Array(d.ids[..<k])
                var chosen: Engine.PreparedStep
                var hit = false
                if k >= 1, let step = pool.removeValue(forKey: k) {
                    chosen = step; hit = true
                } else if let i = encoded.firstIndex(where: { $0.pos == pos && $0.guesses == k }) {
                    chosen = encoded.remove(at: i).step; hit = true
                } else if k >= 1, let step = engine.prepareAnyPosition(count: k + 1) {
                    chosen = step
                } else {
                    chosen = engine.prepare(pos: pos, count: k + 1)
                }
                encoded = []
                if hit { neural.prepared += 1 }
                let cb = chosen.fill(at: pos, [anchor] + guesses)
                let n = check(cb, guesses, chosen, collectHeads: true) {
                    // While the GPU checks, encode the next draft and refill the check pool.
                    drafter.startDeferred(at: pos)
                    if k >= 1 { refillPool(k) }
                    fillPool(while: cb)
                }
                pace.learn(tokens: n + 1, ms: now() - t)
                neural = (neural.steps + 1, neural.guessed + k, neural.kept + n, neural.prepared, neural.ms + now() - t)
            } else {
                while running.count < 2 && issued < total - 1 {
                    submit(engine.step(pos: issued, head: true))
                    issued += 1
                }
                retire()
                text.append(Int(ids[text.tokens.count - 1]))
                pace.rested()
            }
            // Follow the plain speed only over two plain steps in a row.
            let t = now()
            if running.count == 1 && !neurally && copies.isEmpty { pace.plain += 0.1 * (min(t - clock, 2 * pace.plain) - pace.plain) }
            clock = t
            done = stopped()
        }
        // Leave nothing that belongs to later positions: steps under way, steps encoded ahead, tokens past the stop.
        while !running.isEmpty { retire() }
        engine.drafter?.discardPending()
        encoded = []
        text.cut(to: end)
        return done ? .stop : .count
    }

    /// Speed of the last answer.
    func timing(prompt: Int, reading: Double, written: Int, writing: Double) -> String {
        var out = String(format: "prompt %d tokens in %.2f s | decode %d tokens", prompt, reading, written - 1)
        if written > 1 && writing > 0 {
            let steps = Double(written - 1)
            out += String(format: ": %.1f tok/s, %.2f ms wall, %.2f ms GPU per token", steps / writing, writing / steps * 1e3, gpu / steps * 1e3)
        }
        if copied.steps > 0 { out += " | \(copied.steps) copy steps kept \(copied.kept) of \(copied.guessed) guesses" }
        if neural.steps > 0 {
            out += String(format: " | %d neural steps kept %d of %d guesses, %d prepared, %.1f ms each, encoding %.1f ms", neural.steps, neural.kept,
                          neural.guessed, neural.prepared, neural.ms / Double(neural.steps), pace.encode)
            if countHeads {
                let sorted = headCounts.sorted()
                if sorted.isEmpty {
                    out += " | head counts n=0"
                } else {
                    let n = sorted.count, med: Double = n % 2 == 1 ? Double(sorted[n / 2])
                        : Double(sorted[n / 2 - 1] + sorted[n / 2]) / 2
                    let p90 = sorted[min(n - 1, Int(ceil(0.9 * Double(n))) - 1)]
                    out += String(format: " | head counts n=%d min=%d median=%.1f p90=%d max=%d sum=%d",
                                  n, sorted[0], med, p90, sorted[n - 1], sorted.reduce(0, +))
                }
            }
        }
        return out + "\n"
    }
}

/// IX_DRAFTER=path of the DFlash2 safetensors file adds a neural drafter for text that does not repeat.
func addDrafter(to engine: Engine, library: String) {
    guard let path = ProcessInfo.processInfo.environment["IX_DRAFTER"], engine.headAvailable else { return }
    let table = URL(fileURLWithPath: library).deletingLastPathComponent().appendingPathComponent("draft_head.bin").path
    engine.drafter = Drafter(path: path, rough: table, engine: engine)
}
