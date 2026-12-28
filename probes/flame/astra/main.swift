// Costs inside the real step, without a profiler.
//   cut MODEL IDS_FILE WIDTH leave REPS PART PARTS   leave one kind of kernel out, paired with the full step
//   cut MODEL IDS_FILE WIDTH stop REPS PART PARTS    stop after stage k, for the timeline
//   cut MODEL IDS_FILE WIDTH list                    every dispatch with its stage
// The last WIDTH tokens of the text are the step. Data left over from the full step before keeps every input real.
import Foundation
import Metal
setbuf(stdout, nil)
func fail(_ m: String, status: Int32 = 2) -> Never { print(m); exit(status) }
let contextLimit = 524_288
let args = CommandLine.arguments
let library = URL(fileURLWithPath: ProcessInfo.processInfo.environment["IX_LIB"]!).path
let ids = try! String(contentsOfFile: args[2], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
let width = Int(args[3])!, mode = args[4]
let engine = Engine(model: args[1], library: library, cap: max(ids.count + 1, 64), chunk: min(256, ids.count), sampling: nil)
let start = ids.count - width
var gpuTotal = 0.0
func finish(_ cb: MTLCommandBuffer) -> Double {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    gpuTotal += ms
    if mode == "pair" && (gpuTotal > 1900 || (pos == start && ms > 50)) {
        fail("[M] interrupted pair on GPU budget total_ms=\(gpuTotal) last_ms=\(ms)")
    }
    return ms
}
// Cost does not depend on what older cache rows hold, so CUT_READ limits how much of a long text is really read.
var pos = max(0, start - (Int(ProcessInfo.processInfo.environment["CUT_READ"] ?? "") ?? start))
while pos < start {
    let end = min(pos + engine.chunk, start)
    let cb = engine.step(pos: pos, prompt: ids[pos..<end], heads: end == start ? 1 : 0)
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
if mode == "list" { for d in listing { print(d.stage, d.name, d.groups) }; exit(0) }
let reps = Int(args[5])!, part = Int(args[6])!, parts = Int(args[7])!
for _ in 0..<12 { let cb = encode(); cb.commit(); spent += finish(cb) }  // bring the clock up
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
if mode == "pair" {
    // cut MODEL IDS_FILE WIDTH pair REPS 0 1 NAME[,NAME]   candidate against today, both orders, all lasting outputs compared
    let names = Set(args[8].split(separator: ",").map(String.init))
    func other() -> MTLCommandBuffer { Cut.variant = names; defer { Cut.variant = [] }; return encode() }
    func state() -> [Data] {
        [engine.keys, engine.values, engine.history, engine.generated].map { Data(bytes: $0.contents(), count: $0.length) }
            + (0..<width).map { Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState($0))) }
    }
    let today = state()
    if width == 1 {
        let trace = engine.device.makeBuffer(length:48*engine.captureBytes, options:.storageModeShared)!
        engine.capture = trace
        let a = encode()
        a.commit()
        spent += finish(a)
        let expected = Data(bytes:trace.contents(),count:trace.length)
        memset(trace.contents(),0xff,trace.length)
        Cut.log = []
        let b = other()
        let chosen = Cut.log!
        Cut.log = nil
        b.commit()
        spent += finish(b)
        engine.capture = nil
        expected.withUnsafeBytes { gold in
            for i in 0..<48 {
                let off = i*engine.captureBytes
                guard memcmp(gold.baseAddress!+off,trace.contents()+off,engine.captureBytes)==0 else {
                    fail("DIFFERENT visit scratch at visit \(i)",status:1)
                }
            }
        }
        for key in names {
            let expectedCount = ["fold":44,"mlp-fold":24,"r2u3":88,"r2u4":88,"r2u6":88,"mx":8][key]!
            let label = key.hasSuffix("fold") ? "attn_res_pair" : key == "mx" ? "mx_simd" : key
            let actual = chosen.filter { $0.name == label }.count
            guard actual == expectedCount else { fail("inactive \(key) count=\(actual)") }
            print("[M] active=\(key) calls=\(actual) scratch_visits=48 exact=pass")
        }
    }
    for (_, b) in zip(0..<4, 0...) { _ = b; let c = other(); c.commit(); spent += finish(c)
        guard state() == today else { fail("DIFFERENT outputs with \(args[8])", status: 1) } }
    var ab: [Double] = [], ba: [Double] = [], full: [Double] = [], new: [Double] = []
    var jobs: [() -> MTLCommandBuffer] = []
    for r in 0..<reps { jobs += r % 2 == 0 ? [{ encode() }, other] : [other, { encode() }] }
    let t = run(jobs)
    for r in 0..<reps {
        let (x, y) = r % 2 == 0 ? (t[2 * r], t[2 * r + 1]) : (t[2 * r + 1], t[2 * r])
        full.append(x); new.append(y)
        if r % 2 == 0 { ab.append(x - y) } else { ba.append(x - y) }
    }
    let faster = zip(full, new).filter { $0 > $1 }.count
    print(String(format: "PAIR %@ width=%d today_ms=%.3f new_ms=%.3f AB_saved=%.3f BA_saved=%.3f faster=%d/%d same_bits=1", args[8], width, med(full), med(new), med(ab), med(ba), faster, reps))
} else if mode == "leave" {
    var keys: [String] = [], count: [String: Int] = [:]
    for d in listing {
        let kernel = String(d.name.split(separator: ":")[0])
        for k in Set([kernel, d.name]).sorted() { if count[k] == nil { keys.append(k) }; count[k, default: 0] += 1 }
    }
    let heavy: Set<String> = ["windowed", "windowed_wo", "gemm_step", "attention_ungated", "attention_chunk", "head_screen5f"]
    let light = Set(listing.map { String($0.name.split(separator: ":")[0]) }.filter { !heavy.contains($0) && !$0.hasPrefix("expert") })
    keys.append("LIGHT"); count["LIGHT"] = listing.filter { light.contains(String($0.name.split(separator: ":")[0])) }.count
    for (i, key) in keys.enumerated() where i % parts == part {
        // Without real inputs the head could take its slow path, which the full step never does.
        let set: Set<String> = (key == "LIGHT" ? light : [key]).union(["head_full_fallback"])
        var jobs: [() -> MTLCommandBuffer] = []
        for r in 0..<reps { jobs += r % 2 == 0 ? [{ encode() }, { encode(skip: set) }] : [{ encode(skip: set) }, { encode() }] }
        let t = run(jobs)
        let saved: [Double] = (0..<reps).map { (r: Int) -> Double in
            let d: Double = t[2 * r] - t[2 * r + 1]
            return r % 2 == 0 ? d : -d
        }
        print(String(format: "LEAVE %@ n=%d saved_ms=%.3f min=%.3f max=%.3f us_each=%.2f", key, count[key]!, med(saved), saved.min()!, saved.max()!,
                     med(saved) * 1e3 / Double(count[key]!)))
    }
} else {
    for r in 0..<reps {
        let ks = (1...stages).filter { ($0 + r) % parts == part }, order = r % 2 == 0 ? ks : ks.reversed()
        let t = run(order.map { k in { encode(limit: k) } })
        for (k, ms) in zip(order, t) { print(String(format: "STOP %d %.4f", k, ms)) }
    }
}
let last = encode(); last.commit(); spent += finish(last)
guard answer() == truth else { fail("the full step changed its answer", status: 1) }
print(String(format: "FULL median_ms=%.3f", med((0..<8).map { _ in let cb = encode(); cb.commit(); return finish(cb) })))
print(String(format: "STAGES %d width=%d pos=%d gpu_ms=%.0f answer_kept=1", stages, width, start, spent))
print(String(format: "[M] GPU including prompt and final control %.3f ms", gpuTotal))
