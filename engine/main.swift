// ix: run Inkling-2-Mini-Base, or Inkling-2-Mini (Instruct), on token ids.
//   ix generate MODEL IDS_FILE COUNT     greedy continuation, prints ids and speed
//   ix together MODEL LIST COUNT         greedy continuation of several texts at once; LIST names their ids files
//   ix profile MODEL IDS_FILE COUNT      GPU time per stage of the token after COUNT generated ones
//   ix state MODEL IDS_FILE OUT          caches and last hidden state after the prompt; must not depend on IX_CHUNK
//   ix hidden MODEL IDS_FILE OUT         [tokens, 2304] f32: last hidden state of every token, read in chunks (loss_long.py)
//   ix trace MODEL IDS_FILE OUT          every visit's values, for engine/check.py
//   ix features MODEL IDS_FILE OUT       per token [4,2304] f32: residual before visits 5, 23, 41, then y (drafter input)
//   ix draft MODEL IDS_FILE OUT          per position of the text: 7 guesses and their confidence, and OUT.hidden for
//                                        build_drafter.py (needs IX_DRAFTER)
import Foundation
import Metal

func fail(_ message: String, status: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(status)
}

let args = CommandLine.arguments
let usage = "usage: ix generate|together|profile|state|hidden|trace|features|draft MODEL IDS_FILE COUNT|OUT"
guard args.count == 5 else { fail(usage) }
let mode = args[1]
let count: Int
switch mode {
case "state", "hidden", "trace", "features", "draft": count = 0
case "generate", "together", "profile":
    guard let n = Int(args[4]), n > 0 else { fail("COUNT must be a positive integer") }
    count = n
default: fail(usage)
}

let library = URL(fileURLWithPath: args[0]).deletingLastPathComponent().appendingPathComponent("ix.metallib").path

func finish(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
}

let contextLimit = 524_288  // Base text_config.model_max_length [S]
if mode == "together" {
    together(model: args[2], library: library, list: args[3], count: count)
    exit(0)
}

guard let input = try? String(contentsOfFile: args[3], encoding: .utf8) else {
    fail("cannot read token ids from \(args[3])")
}
let prompt = input.split(whereSeparator: \.isWhitespace).map { word -> Int in
    guard let id = Int(word), (0..<VOCAB).contains(id) else { fail("invalid token id: \(word)") }
    return id
}
guard !prompt.isEmpty else { fail("no token ids in \(args[3])") }

// The prompt produces the first token. Profile runs one additional step.
let extra = max(0, count - 1) + (mode == "profile" ? 1 : 0)
guard extra <= contextLimit - prompt.count else { fail("sequence exceeds \(contextLimit) positions") }
// Prompt tokens per GPU step. Any size gives the same bits; IX_CHUNK exists to check that.
let limit = Int(ProcessInfo.processInfo.environment["IX_CHUNK"] ?? "") ?? KVLayout.chunk
let wanted = ["trace", "features", "draft"].contains(mode) ? 1 : min(max(limit, 1), KVLayout.chunk, prompt.count)
// Copy drafting gives the same tokens, faster when the text repeats itself. IX_DRAFT=0 turns it off.
let drafting = mode == "generate" && ProcessInfo.processInfo.environment["IX_DRAFT"] != "0"
let engine = Engine(model: args[2], library: library, cap: max(prompt.count + extra, 64),
                    chunk: drafting ? max(wanted, KVLayout.draft) : wanted)
let chunk = min(wanted, engine.chunk)
// IX_DRAFTER=path of the DFlash2 safetensors file adds a neural drafter for text that does not repeat.
if let path = ProcessInfo.processInfo.environment["IX_DRAFTER"], engine.headAvailable, drafting || mode == "draft" {
    let table = URL(fileURLWithPath: library).deletingLastPathComponent().appendingPathComponent("draft_head.bin").path
    engine.drafter = Drafter(path: path, rough: table, engine: engine)
}

if mode == "trace" {
    var out = Data()
    let sizes = [("q", 3072), ("attn", 3072), ("moe_x", H), ("gamma", 8), ("moe_out", H), ("F", H)]
    for (pos, id) in prompt.enumerated() {
        engine.setToken(id)
        engine.onVisit = { v, _ in
            for (name, n) in sizes { out.append(Data(buffer: engine.floats(name, n))) }
            let ids = engine.at("ids")
            out.append(Data(bytes: ids.0.contents() + ids.1, count: 32))
            let row = engine.kv.offset(visit: v, pos: pos)
            for cache in [engine.keys, engine.values] {
                out.append(Data(bytes: cache.contents() + row, count: KVLayout.rowBytes))
            }
        }
        let cb = engine.step(pos: pos, head: true)
        cb.commit()
        finish(cb)
        out.append(Data(buffer: engine.floats("y", H)))
        out.append(Data(bytes: engine.generated.contents() + pos * 4, count: 4))
    }
    try! out.write(to: URL(fileURLWithPath: args[4]))
} else if mode == "hidden" {
    var out = Data()
    for pos in stride(from: 0, to: prompt.count, by: chunk) {
        let end = min(pos + chunk, prompt.count)
        let cb = engine.step(pos: pos, prompt: prompt[pos..<end], heads: end - pos)
        cb.commit()
        finish(cb)
        for t in 0..<end - pos { out.append(Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState(t)))) }
    }
    try! out.write(to: URL(fileURLWithPath: args[4]))
} else if mode == "draft" {
    guard let drafter = engine.drafter else { fail("draft needs IX_DRAFTER and the head table") }
    var out = "", gpu: [Double] = [], hidden = Data()
    for n in 1..<prompt.count {
        engine.setToken(prompt[n - 1])
        let cb = engine.step(pos: n - 1, head: false)
        cb.commit()
        finish(cb)
        if n == prompt.count - 1 { drafter.profile = Profile(engine.device) }  // time the stages of the last one
        drafter.start(after: prompt[n], at: n)
        let d = drafter.finish()
        gpu.append(d.gpu * 1e3)
        hidden.append(drafter.hidden)
        drafter.profile?.report()
        drafter.profile = nil
        out += "\(n) " + d.ids.map(String.init).joined(separator: " ") + " " + d.confidence.map { String(format: "%.4f", $0) }.joined(separator: " ") + "\n"
    }
    try! out.write(toFile: args[4], atomically: true, encoding: .utf8)
    try! hidden.write(to: URL(fileURLWithPath: args[4] + ".hidden"))
    print(String(format: "drafter median GPU %.2f ms", gpu.sorted()[gpu.count / 2]))
} else if mode == "features" {
    var out = Data()
    for (pos, id) in prompt.enumerated() {
        engine.setToken(id)
        engine.onVisit = { v, slot in
            if [4, 22, 40].contains(v) { out.append(Data(buffer: UnsafeBufferPointer(rebasing: engine.floats("R", 8 * H)[(slot * H)..<((slot + 1) * H)]))) }
        }
        let cb = engine.step(pos: pos, head: true)
        cb.commit()
        finish(cb)
        out.append(Data(buffer: engine.floats("y", H)))
    }
    try! out.write(to: URL(fileURLWithPath: args[4]))
} else {
    // One step is encoded while another runs.
    var running: [MTLCommandBuffer] = [], gpu = 0.0
    func retire() { let cb = running.removeFirst(); finish(cb); gpu += cb.gpuEndTime - cb.gpuStartTime }
    let t0 = ProcessInfo.processInfo.systemUptime
    for pos in stride(from: 0, to: prompt.count, by: chunk) {
        let end = min(pos + chunk, prompt.count)
        if mode == "profile" && pos == chunk { engine.profile = Profile(engine.device) }  // the second chunk
        let cb = engine.step(pos: pos, prompt: prompt[pos..<end], heads: end == prompt.count ? 1 : 0)
        cb.commit()
        running.append(cb)
        if running.count == 2 || mode == "profile" { retire() }
        if let p = engine.profile {
            print("prompt chunk of \(end - pos) tokens")
            p.report()
            engine.profile = nil
        }
    }
    while !running.isEmpty { retire() }
    if mode == "state" {  // everything the prompt leaves behind
        var out = Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState((prompt.count - 1) % chunk)))
        for b in [engine.keys, engine.values] { out.append(Data(bytes: b.contents(), count: b.length)) }
        // Older conv inputs are never read again, and how many are kept depends on the chunk.
        for stream in 0..<48 * 4 { for lag in 0..<4 {
            let slot = (prompt.count - 1 - lag + KVLayout.past) % KVLayout.past
            out.append(Data(bytes: engine.history.contents() + (stream * KVLayout.past + slot) * H * 4, count: H * 4))
        } }
        out.append(Data(bytes: engine.generated.contents() + (prompt.count - 1) * 4, count: 4))
        try! out.write(to: URL(fileURLWithPath: args[4]))
        exit(0)
    }
    let t1 = ProcessInfo.processInfo.systemUptime
    // Generation: the GPU feeds itself the next token.
    gpu = 0
    let ids = engine.generated.contents().bindMemory(to: UInt32.self, capacity: engine.cap)
    var text = CopyDraft(), pace = DraftPace(), issued = prompt.count, steps = 0, guessed = 0, kept = 0
    if let drafter = engine.drafter { pace.right = drafter.shape.right }
    var neural = (steps: 0, guessed: 0, kept: 0, prepared: 0, ms: 0.0)
    for id in prompt { text.append(id) }
    text.prompt = prompt.count
    text.append(Int(ids[prompt.count - 1]))
    let total = prompt.count + count
    func now() -> Double { ProcessInfo.processInfo.systemUptime * 1e3 }
    /// Wait for a step that checked guesses. Keep those equal to the engine's own picks, plus the pick after them.
    func check(_ cb: MTLCommandBuffer, _ guesses: [Int], meanwhile: () -> Void = {}) -> Int {
        let pos = text.tokens.count - 1
        cb.commit()
        running.append(cb)
        meanwhile()
        retire()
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
    /// Steps encoded before their token ids are known.
    var encoded: [(pos: Int, guesses: Int, step: Engine.PreparedStep)] = []
    func encodeAhead(_ pos: Int, _ guesses: Int) {
        let t = now()
        encoded.append((pos, guesses, engine.prepare(pos: pos, count: guesses + 1)))
        pace.encode += 0.1 * (now() - t - pace.encode)
    }
    // IX_STOP=id ends the text right after that token. The tokens before it stay the same.
    let stop = Int(ProcessInfo.processInfo.environment["IX_STOP"] ?? "")
    var end = total, looked = prompt.count
    func stopped() -> Bool {
        while looked < text.tokens.count {
            looked += 1
            if text.tokens[looked - 1] == stop { end = looked; return true }
        }
        return false
    }
    var clock = now()
    while text.tokens.count < total, !stopped() {
        let pos = text.tokens.count - 1, limit = min(total - text.tokens.count, engine.chunk) - 1
        let copies = drafting ? text.guesses(limit: limit) : []
        let neurally = copies.isEmpty && engine.drafter != nil && pace.rest == 0 && limit >= 7
        if (neurally || !copies.isEmpty) && !running.isEmpty {  // finish what is under way, then look again
            retire()
            text.append(Int(ids[text.tokens.count - 1]))
        } else if !copies.isEmpty {
            let input = [text.tokens[pos]] + copies
            steps += 1
            guessed += copies.count
            if let room = engine.drafter?.makeRoom(at: pos) { running.append(room); retire() }
            kept += check(engine.step(pos: pos, prompt: input[...], heads: input.count), copies)
        } else if neurally, let drafter = engine.drafter {
            let anchor = text.tokens[pos], t = now()
            drafter.start(after: anchor, at: pos)
            if !encoded.contains(where: { $0.pos == pos }) { encodeAhead(pos, pace.ahead([])[0].guesses) }
            let d = drafter.finish()
            gpu += d.gpu
            let here = encoded.filter { $0.pos == pos }
            let k = pace.choose(d.confidence, limit: limit, ready: Set(here.map(\.guesses))), guesses = Array(d.ids[..<k])
            if let hit = here.first(where: { $0.guesses == k }) { neural.prepared += 1; encoded = [hit] }
            else { encoded = []; encodeAhead(pos, k) }
            let cb = encoded.removeLast().step.fill([anchor] + guesses)
            let n = check(cb, guesses) {
                // While the GPU checks, the CPU encodes the likeliest steps after this one.
                for next in pace.ahead(d.confidence[..<k]).prefix(8) where pos + next.kept + 8 < total {
                    if cb.status == .completed { break }
                    encodeAhead(pos + next.kept + 1, next.guesses)
                }
            }
            pace.learn(tokens: n + 1, ms: now() - t)
            neural = (neural.steps + 1, neural.guessed + k, neural.kept + n, neural.prepared, neural.ms + now() - t)
        } else {
            while running.count < 2 && issued < total - 1 {
                let cb = engine.step(pos: issued, head: true)
                cb.commit()
                running.append(cb)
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
    }
    if end == total { _ = stopped() }  // the last step may have written it
    while !running.isEmpty { retire() }
    let written = end - prompt.count
    let wall = ProcessInfo.processInfo.systemUptime - t1
    if mode == "profile" {
        engine.profile = Profile(engine.device)
        let cb = engine.step(pos: prompt.count + count - 1, head: true)
        cb.commit()
        finish(cb)
        engine.profile!.report()
    }
    print(text.tokens[prompt.count..<end].map(String.init).joined(separator: " "))
    var timing = String(format: "prompt %d tokens in %.2f s | decode %d tokens", prompt.count, t1 - t0, written - 1)
    if written > 1 && wall > 0 {
        let steps = Double(written - 1)
        timing += String(format: ": %.1f tok/s, %.2f ms wall, %.2f ms GPU per token",
                         steps / wall, wall / steps * 1e3, gpu / steps * 1e3)
    }
    if steps > 0 { timing += " | \(steps) copy steps kept \(kept) of \(guessed) guesses" }
    if neural.steps > 0 {
        timing += String(format: " | %d neural steps kept %d of %d guesses, %d prepared, %.1f ms each, encoding %.1f ms", neural.steps, neural.kept,
                         neural.guessed, neural.prepared, neural.ms / Double(neural.steps), pace.encode)
    }
    FileHandle.standardError.write(Data((timing + "\n").utf8))
}
