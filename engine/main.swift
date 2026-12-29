// ix: run Inkling-2-Mini-Base, or Inkling-2-Mini (Instruct), on token ids.
//   ix generate MODEL IDS_FILE COUNT     continuation, prints ids and speed
//   ix chat MODEL ROOM STOP              a chat on stdin and stdout that keeps its caches (packets/D-CHAT-KEEP.md)
//        both take [--temp T] [--seed S] at the end. Without --temp, or at 0, every token is the best one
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

extension Sampling {
    /// --temp T and --seed S. No temperature, or 0, takes the best token: nil.
    static func parse(_ options: ArraySlice<String>) -> Sampling? {
        var given: [String: String] = [:], rest = options
        while let name = rest.popFirst() {
            guard ["--temp", "--seed"].contains(name) else { fail("unknown option \(name)") }
            guard given[name] == nil else { fail("\(name) is given twice") }
            guard let value = rest.popFirst() else { fail("\(name) needs a value") }
            given[name] = value
        }
        guard let temp = given["--temp"] else {
            if given["--seed"] != nil { fail("--seed needs --temp") }
            return nil
        }
        guard let seed = UInt32(given["--seed"] ?? "0") else { fail("--seed must be a whole number from 0 to \(UInt32.max)") }
        // Outside this range the scores of a drafter without a cap could overflow.
        guard let t = Double(temp), t == 0 || (0.01...100).contains(t) else { fail("--temp must be 0, or 0.01 to 100") }
        return t == 0 ? nil : Sampling(seed: seed, invT: 1 / Float(t))
    }
}

let args = CommandLine.arguments
let usage = "usage: ix generate|chat|together|profile|state|hidden|trace|features|draft MODEL IDS_FILE COUNT|OUT, or ix chat MODEL ROOM STOP. generate and chat take --temp T and --seed S at the end"
guard args.count >= 5 else { fail(usage) }
let mode = args[1]
guard args.count == 5 || mode == "generate" || mode == "chat" else { fail(usage) }
let sampling = Sampling.parse(args[5...])
let count: Int
switch mode {
case "state", "hidden", "trace", "features", "draft", "first", "pairs": count = 0
case "chat":
    count = 0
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
// Prompt tokens per GPU step. Any size gives the same bits; IX_CHUNK exists to check that.
let limit = min(max(Int(ProcessInfo.processInfo.environment["IX_CHUNK"] ?? "") ?? KVLayout.chunk, 1), KVLayout.chunk)
let draftingAllowed = ProcessInfo.processInfo.environment["IX_DRAFT"] != "0"
if mode == "first" {  // args[3] unused, args[4] the folder
    let engine = Engine(model: args[2], library: library, cap: 64, chunk: KVLayout.chunk)
    if args[4] == "check" {  // LAB
        for (w, s) in [(1, 8), (8, 8), (2, 64), (4, 64), (16, 64)] { print("width \(w): rows and differences", engine.checkFirst(width: w, step: s)) }
        exit(0)
    }
    FirstLayer.write(model: args[2], to: URL(fileURLWithPath: args[4]), rows: engine.firstLayerRows)
    exit(0)
}
if mode == "chat" {
    guard let room = Int(args[3]), (64...contextLimit).contains(room) else { fail("ROOM must be 64 to \(contextLimit) tokens") }
    guard let stop = Int(args[4]), (0..<VOCAB).contains(stop) else { fail("STOP must be a token id") }
    chat(model: args[2], library: library, room: room, stop: stop, chunk: limit, drafting: draftingAllowed, sampling: sampling)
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
let wanted = ["trace", "features", "draft"].contains(mode) ? 1 : min(limit, prompt.count)
// Copy drafting gives the same tokens, faster when the text repeats itself. IX_DRAFT=0 turns it off.
let drafting = mode == "generate" && draftingAllowed
let engine = Engine(model: args[2], library: library, cap: max(prompt.count + extra, 64),
                    chunk: drafting ? max(wanted, KVLayout.draft) : wanted, sampling: sampling)
let chunk = min(wanted, engine.chunk)
if drafting || mode == "draft" { addDrafter(to: engine, library: library) }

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
        let cb = engine.step(pos: pos, prompt: prompt[pos..<end], heads: end - pos, reading: true)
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
} else if mode == "pairs" {  // LAB: args[4] = width,formA,formB,pairs,rest ms
    let a = args[4].split(separator: ",").map { Int($0)! }, n = a[0], at = prompt.count - n
    for pos in stride(from: 0, to: at, by: 512) {
        let cb = engine.step(pos: pos, prompt: prompt[pos..<min(pos + 512, at)], heads: 0, reading: true)
        cb.commit(); finish(cb)
    }
    let past = Data(bytes: engine.history.contents(), count: engine.history.length)
    func one(_ form: Int) -> (Double, Data) {
        engine.form = form
        if n > 29 { past.withUnsafeBytes { memcpy(engine.history.contents(), $0.baseAddress!, $0.count) } }
        let cb: MTLCommandBuffer
        if n == 1 { engine.setToken(prompt[at]); cb = engine.step(pos: at, head: true) }
        else { cb = engine.step(pos: at, prompt: prompt[at..<at + n], heads: n <= 8 ? n : 0, reading: n > 8) }
        cb.commit(); finish(cb)
        var d = Data()
        if n <= 8 {
            for t in 0..<n { d.append(Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState(t)))) }
            d.append(Data(bytes: engine.generated.contents() + at * 4, count: n * 4))
        } else { let r = engine.at("R"); for t in 0..<n { d.append(Data(bytes: r.0.contents() + r.1 + t * engine.arenaBytes + 4 * H * 4, count: H * 4)) } }
        return ((cb.gpuEndTime - cb.gpuStartTime) * 1e3, d)
    }
    var gains: [[Double]] = [[], []], base: [Double] = []
    for k in 0..<a[3] {
        if k % a[5] == 0 { usleep(UInt32(a[4] * 1000)); _ = one(a[1]) }
        let order = k % 2, first = one(a[1 + order]), second = one(a[2 - order])
        let (x, y) = order == 0 ? (first, second) : (second, first)
        precondition(x.1 == y.1, "different bits")
        gains[order].append(x.0 - y.0); base.append(x.0)
    }
    func med(_ x: [Double]) -> Double { x.sorted()[x.count / 2] }
    print(String(format: "PAIR pos=%d width=%d forms=%d/%d base=%.3f ms saved AB=%+.3f BA=%+.3f faster=%d/%d same_bits=1", at, n, a[1], a[2],
                 med(base), med(gains[0]), med(gains[1]), (gains[0] + gains[1]).filter { $0 > 0 }.count, a[3]))
} else {
    let stop = Int(ProcessInfo.processInfo.environment["IX_STOP"] ?? "")  // ends the text right after that token
    let writer = Writer(engine, chunk: chunk, drafting: drafting, stop: stop)
    writer.profiling = mode == "profile"
    let t0 = ProcessInfo.processInfo.systemUptime
    writer.read(prompt)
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
    _ = writer.write(count)
    let wall = ProcessInfo.processInfo.systemUptime - t1, new = writer.text.tokens[prompt.count...]
    if mode == "profile" {
        engine.profile = Profile(engine.device)
        let cb = engine.step(pos: prompt.count + count - 1, head: true)
        cb.commit()
        finish(cb)
        engine.profile!.report()
    }
    print(new.map(String.init).joined(separator: " "))
    FileHandle.standardError.write(Data(writer.timing(prompt: prompt.count, reading: t1 - t0, written: new.count, writing: wall).utf8))
}
