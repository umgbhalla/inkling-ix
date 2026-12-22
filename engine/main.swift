// ix: run Inkling-2-Mini-Base on token ids.
//   ix generate MODEL IDS_FILE COUNT     greedy continuation, prints ids and speed
//   ix profile MODEL IDS_FILE COUNT      GPU time per stage of the token after COUNT generated ones
//   ix state MODEL IDS_FILE OUT          caches and last hidden state after the prompt; must not depend on IX_CHUNK
//   ix hidden MODEL IDS_FILE OUT         [tokens, 2304] f32: last hidden state of every token, read in chunks (loss_long.py)
//   ix trace MODEL IDS_FILE OUT          every visit's values, for engine/check.py
//   ix features MODEL IDS_FILE OUT       per token [4,2304] f32: residual before visits 5, 23, 41, then y (drafter input)
import Foundation
import Metal

func fail(_ message: String, status: Int32 = 2) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(status)
}

let args = CommandLine.arguments
let usage = "usage: ix generate|profile|state|hidden|trace|features MODEL IDS_FILE COUNT|OUT"
guard args.count == 5 else { fail(usage) }
let mode = args[1]
let count: Int
switch mode {
case "state", "hidden", "trace", "features": count = 0
case "generate", "profile":
    guard let n = Int(args[4]), n > 0 else { fail("COUNT must be a positive integer") }
    count = n
default: fail(usage)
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
let contextLimit = 524_288  // Base text_config.model_max_length [S]
let extra = max(0, count - 1) + (mode == "profile" ? 1 : 0)
guard extra <= contextLimit - prompt.count else { fail("sequence exceeds \(contextLimit) positions") }
let library = URL(fileURLWithPath: args[0]).deletingLastPathComponent().appendingPathComponent("ix.metallib").path
// Prompt tokens per GPU step. Any size gives the same bits; IX_CHUNK exists to check that.
let limit = Int(ProcessInfo.processInfo.environment["IX_CHUNK"] ?? "") ?? KVLayout.chunk
let wanted = ["trace", "features"].contains(mode) ? 1 : min(max(limit, 1), KVLayout.chunk, prompt.count)
// Copy drafting gives the same tokens, faster when the text repeats itself. IX_DRAFT=0 turns it off.
let drafting = mode == "generate" && ProcessInfo.processInfo.environment["IX_DRAFT"] != "0"
let engine = Engine(model: args[2], library: library, cap: max(prompt.count + extra, 64),
                    chunk: drafting ? max(wanted, KVLayout.draft) : wanted)
let chunk = min(wanted, engine.chunk)

func finish(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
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
    var text = CopyDraft(), issued = prompt.count, steps = 0, guessed = 0, kept = 0
    for id in prompt { text.append(id) }
    text.append(Int(ids[prompt.count - 1]))
    let total = prompt.count + count
    while text.tokens.count < total {
        let guesses = drafting ? text.guesses(limit: min(total - text.tokens.count, engine.chunk) - 1) : []
        if !guesses.isEmpty && !running.isEmpty {  // finish what is under way, then look again
            retire()
            text.append(Int(ids[text.tokens.count - 1]))
        } else if !guesses.isEmpty {
            let pos = text.tokens.count - 1, input = [text.tokens[pos]] + guesses
            let cb = engine.step(pos: pos, prompt: input[...], heads: input.count)
            cb.commit()
            running.append(cb)
            retire()
            steps += 1
            guessed += guesses.count
            var n = 0
            text.append(Int(ids[pos]))
            while n < guesses.count, guesses[n] == Int(ids[pos + n]) {
                n += 1
                text.append(Int(ids[pos + n]))
            }
            kept += n
            issued = text.tokens.count - 1
            engine.setToken(text.tokens[issued])
        } else {
            while running.count < 2 && issued < total - 1 {
                let cb = engine.step(pos: issued, head: true)
                cb.commit()
                running.append(cb)
                issued += 1
            }
            retire()
            text.append(Int(ids[text.tokens.count - 1]))
        }
    }
    let wall = ProcessInfo.processInfo.systemUptime - t1
    if mode == "profile" {
        engine.profile = Profile(engine.device)
        let cb = engine.step(pos: prompt.count + count - 1, head: true)
        cb.commit()
        finish(cb)
        engine.profile!.report()
    }
    print(text.tokens[prompt.count...].map(String.init).joined(separator: " "))
    var timing = String(format: "prompt %d tokens in %.2f s | decode %d tokens", prompt.count, t1 - t0, count - 1)
    if count > 1 && wall > 0 {
        let steps = Double(count - 1)
        timing += String(format: ": %.1f tok/s, %.2f ms wall, %.2f ms GPU per token",
                         steps / wall, wall / steps * 1e3, gpu / steps * 1e3)
    }
    if steps > 0 { timing += " | \(steps) copy steps kept \(kept) of \(guessed) guesses" }
    FileHandle.standardError.write(Data((timing + "\n").utf8))
}
