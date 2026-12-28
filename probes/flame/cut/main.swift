// Costs inside the real step, without a profiler.
//   cut MODEL IDS_FILE WIDTH leave REPS PART PARTS   leave one kind of kernel out, paired with the full step
//   cut MODEL IDS_FILE WIDTH stop REPS PART PARTS    stop after stage k, for the timeline
//   cut MODEL IDS_FILE WIDTH list                    every dispatch with its stage, the picks behind the indirect ones, the time
// The last WIDTH tokens of the text are the step. Data left over from the full step before keeps every input real.
import Foundation
import Metal
setbuf(stdout, nil)
func fail(_ m: String, status: Int32 = 2) -> Never { print(m); exit(status) }
let contextLimit = 524_288
let args = CommandLine.arguments
if let on = ProcessInfo.processInfo.environment["CUT_ON"] { Cut.variant = Set(on.split(separator: ",").map(String.init)) }
let library = URL(fileURLWithPath: ProcessInfo.processInfo.environment["IX_LIB"]!).path
let ids = try! String(contentsOfFile: args[2], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
let width = Int(args[3])!, mode = args[4]
Cut.numerical = mode == "matrix"
Cut.pairing = mode == "pair" || Cut.numerical
if Cut.numerical {
    guard [1,4,8].contains(width), ids.count < 4096, !Cut.on("matrix") else { fail("invalid matrix comparison") }
}
let engine = Engine(model: args[1], library: library, cap: max(ids.count + 1, 64), chunk: min(256, ids.count), sampling: nil)
let start = ids.count - width
var gpuMS = 0.0
func finish(_ cb: MTLCommandBuffer) -> Double {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    gpuMS += ms
    if gpuMS > 1900 { fail("[M] GPU budget exceeded at \(gpuMS) ms") }
    return ms
}
// Cost does not depend on what older cache rows hold, so CUT_READ limits how much of a long text is really read.
var pos = max(0, start - (Int(ProcessInfo.processInfo.environment["CUT_READ"] ?? "") ?? start))
while pos < start {
    let end = min(pos + engine.chunk, start)
    let cb = engine.step(pos: pos, prompt: ids[pos..<end], heads: end == start ? 1 : 0, reading: !Cut.pairing)
    cb.commit(); _ = finish(cb); pos = end
}
func encode(skip: Set<String> = [], limit: Int = .max) -> MTLCommandBuffer {
    Cut.skip = skip; Cut.limit = limit
    defer { Cut.skip = []; Cut.limit = .max }
    return engine.step(pos: start, prompt: ids[start...], heads: width)
}
Cut.log = []
var spent = 0.0
let first = encode(); first.commit(); spent += finish(first)
let listing = Cut.log!; Cut.log = nil
func answer() -> [UInt32] { (0..<width).map { engine.generated.contents().load(fromByteOffset: (start + $0) * 4, as: UInt32.self) } }
let truth = answer(), stages = listing.last!.stage + 1
if mode == "list" {
    for d in listing { print(d.stage, d.name, d.groups) }
    Cut.freeze = .record; let cb = encode(); cb.commit(); spent += finish(cb); Cut.freeze = .off
    func row(_ x: [UInt32]) -> String { x.map(String.init).joined(separator: ",") }
    for v in 0..<48 { print("ROUTE", v, row(Cut.recorded(v, width * 8))) }
    // Tokens still able to win after the screen. A step without the screened head has none.
    if listing.contains(where: { $0.name.hasPrefix("head_gather") }) {
        print("SHORTLIST", row((0..<width).map { engine.headCtrl.contents().load(fromByteOffset: $0 * 20, as: UInt32.self) }))
    }
    for _ in 0..<4 { let cb = encode(); cb.commit(); spent += finish(cb) }
    print(String(format: "FULL median_ms=%.3f", med(run((0..<16).map { _ in { encode() } }))))
    print(String(format: "[M] total_gpu_ms=%.3f", gpuMS))
    exit(0)
}
let reps = Int(args[5])!, part = Int(args[6])!, parts = Int(args[7])!
if !Cut.pairing {  // both arms use the expert picks of the full step
    Cut.freeze = .record; let cb = encode(); cb.commit(); spent += finish(cb); Cut.freeze = .replay
}
let cold = spent
repeat { let cb = encode(); cb.commit(); spent += finish(cb) } while !Cut.pairing && spent - cold < 120
if Cut.pairing { let cb = encode(); cb.commit(); spent += finish(cb) }
func med(_ x: [Double]) -> Double { let s = x.sorted(); return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2 }

/// Encode everything first, so that the GPU does not wait for the CPU between two steps.
func run(_ jobs: [() -> MTLCommandBuffer]) -> [Double] {
    var out: [Double] = []
    for batch in stride(from: 0, to: jobs.count, by: 16) {
        let cbs = jobs[batch..<min(batch + 16, jobs.count)].map { $0() }
        for _ in 0..<2 { let cb = encode(); cb.commit(); spent += finish(cb) }
        for cb in cbs { cb.commit(); let t = finish(cb); spent += t; out.append(t) }
    }
    return out
}
if Cut.pairing {
    // cut MODEL IDS_FILE WIDTH pair REPS 0 1 NAME[,NAME]   candidate against today, both orders, all lasting outputs compared
    let names = Set(args[8].split(separator: ",").map(String.init))
    if Cut.numerical {
        guard names == Cut.variant.union(["matrix"]) else { fail("only matrix may differ in numerical mode") }
    } else if names.contains("matrix") { fail("use matrix mode for changed arithmetic") }
    func other() -> MTLCommandBuffer { let was = Cut.variant; Cut.variant = names; defer { Cut.variant = was }; return encode() }
    func state() -> [Data] {
        [engine.keys, engine.values, engine.history, engine.generated].map { Data(bytes: $0.contents(), count: $0.length) }
            + (0..<width).map { Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState($0))) }
    }
    let today = state()
    // Compare actual pipeline objects. Matrix labels, stages and grid sizes cannot mask an inactive switch.
    Cut.log = []
    let trial = other()
    let chosen = Cut.log!
    Cut.log = nil
    let controlPipes = listing.reduce(into: [ObjectIdentifier: Int]()) { $0[$1.pipeline, default: 0] += 1 }
    let trialPipes = chosen.reduce(into: [ObjectIdentifier: Int]()) { $0[$1.pipeline, default: 0] += 1 }
    guard controlPipes != trialPipes else { fail("INACTIVE \(args[8]): identical pipeline counts", status: 1) }
    var changes: [String: Int] = [:]
    for d in listing { changes[String(d.name.prefix { $0 != ":" }), default: 0] -= 1 }
    for d in chosen { changes[String(d.name.prefix { $0 != ":" }), default: 0] += 1 }
    print("[M] pipeline deltas", changes.keys.sorted().filter { changes[$0] != 0 }.map { "\($0)=\(changes[$0]!)" }.joined(separator: " "))
    var reference = today
    var sameBits = true
    if Cut.numerical {
        let calls = chosen.filter { $0.name == (width == 1 ? "matrix_ungated" : "attention_b2") }
        guard calls.count == 48 else { fail("unexpected matrix dispatch count \(calls.count)") }
    }
    for i in 0..<4 {
        let c = i == 0 ? trial : other()
        c.commit(); spent += finish(c)
        let actual = state()
        if Cut.numerical && i == 0 {
            reference = actual
            sameBits = today == actual
            let tokens = zip(truth, answer()).filter { $0 != $1 }.count
            let hidden = zip(today.dropFirst(4), actual.dropFirst(4)).filter { $0 != $1 }.count
            print("[M] matrix changed_ids=\(tokens)/\(width) changed_hidden_rows=\(hidden)/\(width) kv_equal=\(today.prefix(2).elementsEqual(actual.prefix(2)))")
        }
        guard actual == reference else { fail("DIFFERENT outputs with \(args[8])", status: 1) }
    }
    if Cut.numerical {
        let control = encode()
        control.commit(); spent += finish(control)
        guard state() == today else { fail("stock state changed after matrix replay", status: 1) }
    }
    var ab: [Double] = [], ba: [Double] = [], full: [Double] = [], new: [Double] = []
    var jobs: [() -> MTLCommandBuffer] = []
    for r in 0..<reps { jobs += r % 2 == 0 ? [{ encode() }, other] : [other, { encode() }] }
    let t = run(jobs)
    for r in 0..<reps {
        let (x, y) = r % 2 == 0 ? (t[2 * r], t[2 * r + 1]) : (t[2 * r + 1], t[2 * r])
        full.append(x); new.append(y)
        if r % 2 == 0 { ab.append(x - y) } else { ba.append(x - y) }
    }
    print(String(format: "FULL median_ms=%.3f", med(full)))
    let faster = zip(full, new).filter { $0 > $1 }.count
    print(String(format: "PAIR %@ width=%d today_ms=%.3f new_ms=%.3f AB_saved=%.3f BA_saved=%.3f faster=%d/%d same_bits=%d", args[8], width, med(full), med(new), med(ab), med(ba), faster, reps, sameBits ? 1 : 0))
} else if mode == "leave" {
    var keys: [String] = [], count: [String: Int] = [:]
    for d in listing {
        let kernel = String(d.name.split(separator: ":")[0])
        for k in Set([kernel, d.name]).sorted() { if count[k] == nil { keys.append(k) }; count[k, default: 0] += 1 }
    }
    let heavy = ["windowed", "lane_step", "gemm_step", "attention", "head_screen", "expert"]
    let light = Set(listing.map { String($0.name.split(separator: ":")[0]) }.filter { k in !heavy.contains { k.hasPrefix($0) } })
    keys.append("LIGHT"); count["LIGHT"] = listing.filter { light.contains(String($0.name.split(separator: ":")[0])) }.count
    if let only = ProcessInfo.processInfo.environment["CUT_ONLY"] { keys = only.split(separator: ",").map(String.init) }
    var full: [Double] = []
    for (i, key) in keys.enumerated() where i % parts == part {
        guard count[key] != nil else { fail("no dispatch \(key)") }
        let set: Set<String> = key == "LIGHT" ? light : [key]
        var jobs: [() -> MTLCommandBuffer] = []
        for r in 0..<reps { jobs += r % 2 == 0 ? [{ encode() }, { encode(skip: set) }] : [{ encode(skip: set) }, { encode() }] }
        let t = run(jobs)
        full += (0..<reps).map { t[$0 % 2 == 0 ? 2 * $0 : 2 * $0 + 1] }
        let saved: [Double] = (0..<reps).map { (r: Int) -> Double in
            let d: Double = t[2 * r] - t[2 * r + 1]
            return r % 2 == 0 ? d : -d
        }
        print(String(format: "LEAVE %@ n=%d saved_ms=%.3f min=%.3f max=%.3f us_each=%.2f", key, count[key]!, med(saved), saved.min()!, saved.max()!,
                     med(saved) * 1e3 / Double(count[key]!)))
    }
    if !full.isEmpty { print(String(format: "FULL median_ms=%.3f", med(full))) }
} else {
    for r in 0..<reps {
        let ks = (1...stages).filter { ($0 + r) % parts == part }, order = r % 2 == 0 ? ks : ks.reversed()
        let t = run(order.map { k in { encode(limit: k) } })
        for (k, ms) in zip(order, t) { print(String(format: "STOP %d %.4f", k, ms)) }
    }
}
let last = encode(); last.commit(); spent += finish(last)
guard answer() == truth else { fail("the full step changed its answer", status: 1) }
if mode == "stop" {
    print(String(format: "FULL median_ms=%.3f", med((0..<8).map { _ in let cb = encode(); cb.commit(); return finish(cb) })))
}
print(String(format: "[M] total_gpu_ms=%.3f", gpuMS))
print(String(format: "STAGES %d width=%d pos=%d gpu_ms=%.0f answer_kept=1", stages, width, start, spent))
