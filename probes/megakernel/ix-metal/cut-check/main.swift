// Costs inside the real step, without a profiler.
//   cut MODEL IDS_FILE WIDTH leave REPS PART PARTS   leave one kind of kernel out, paired with the full step
//   cut MODEL IDS_FILE WIDTH stop REPS PART PARTS    stop after stage k, for the timeline
//   cut MODEL IDS_FILE WIDTH list                    every dispatch with its stage
//   cut MODEL IDS_FILE WIDTH walk [variant]          check whole file in steps of WIDTH from pos 0; default head-matrix, or head-matrix-all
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
let engine = Engine(model: args[1], library: library, cap: max(ids.count + 1, 64), chunk: min(256, max(ids.count, 8)), sampling: nil)
let start = max(0, ids.count - width)
func finish(_ cb: MTLCommandBuffer) -> Double {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}
var headStep = 0
func headMatrixStats(_ tokens: Int) -> ([Int], [Bool]) {
    let cp = engine.headCtrl.contents().bindMemory(to: UInt32.self, capacity: 5 * max(1, tokens))
    var counts: [Int] = [], fb: [Bool] = []
    for j in 0..<tokens {
        let n = Int(cp[j * 5])
        let f = cp[j * 5 + 3] != 0 || cp[j * 5 + 4] != 0 || n == 0 || n > HEAD_CAP
        counts.append(n); fb.append(f)
    }
    return (counts, fb)
}
@discardableResult
func reportHeadMatrix(width w: Int, tokens: Int, pos at: Int) -> ([Int], [Bool]) {
    let (counts, fb) = headMatrixStats(tokens)
    let cs = counts.map(String.init).joined(separator: ",")
    let fs = fb.map { $0 ? "1" : "0" }.joined(separator: ",")
    print("HEADMATRIX width=\(w) counts=\(cs) fallback=\(fs) step=\(headStep) pos=\(at) tokens=\(tokens)")
    headStep += 1
    return (counts, fb)
}

if mode == "walk" {
    guard width >= 1 && width <= 8 else { fail("walk width must be 1 to 8", status: 2) }
    guard !ids.isEmpty else { fail("empty ids file", status: 2) }
    let walkVariant = args.count > 5 ? args[5] : "head-matrix"
    guard walkVariant == "head-matrix" || walkVariant == "head-matrix-all" else {
        fail("walk variant must be head-matrix or head-matrix-all", status: 2)
    }
    Cut.variant = [walkVariant]
    defer { Cut.variant = [] }
    var at = 0, steps = 0, fallbacks = 0, all: [Int] = []
    while at < ids.count {
        let end = min(at + width, ids.count)
        let chunk = ids[at..<end]
        let cb = engine.step(pos: at, prompt: chunk, heads: chunk.count)
        cb.commit(); _ = finish(cb)
        let (counts, fb) = reportHeadMatrix(width: width, tokens: chunk.count, pos: at)
        all.append(contentsOf: counts)
        fallbacks += fb.filter { $0 }.count
        steps += 1
        at = end
    }
    let sorted = all.sorted(), n = sorted.count
    let med: Double = n % 2 == 1 ? Double(sorted[n / 2])
        : (Double(sorted[n / 2 - 1]) + Double(sorted[n / 2])) / 2
    let p90 = sorted[min(n - 1, max(0, Int(ceil(0.9 * Double(n))) - 1))]
    print(String(format: "HEADMATRIX_SUMMARY variant=%@ width=%d steps=%d tokens=%d min=%d median=%.1f p90=%d max=%d fallbacks=%d fallback_cost_ms=1.55",
                 walkVariant, width, steps, n, sorted.first ?? 0, med, p90, sorted.last ?? 0, fallbacks))
    print("FALLBACK_COST ms=1.55 [M] engine-style normal 1.170 vs forced fallback 2.716 ms/token (probes/results/clean/METAL-perf2-headscreen-engine/run-1.out); 923 MB full-head read floor ~1.81 ms [E]")
    exit(0)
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
if mode == "failtest" {
    func bytes(_ b: MTLBuffer) -> Data { Data(bytes: b.contents(), count: b.length) }
    func snap() -> [Data] {
        [engine.keys, engine.values, engine.history, engine.generated, engine.token].map(bytes)
            + (0..<width).map { Data(buffer: UnsafeBufferPointer(rebasing: engine.finalState($0))) }
    }
    let clean = snap()
    Cut.variant = ["stay-controller"]
    let failed = encode(); failed.commit(); _ = finish(failed)
    Cut.variant = []
    let c = engine.stayCounters()
    print("STAYFAIL failed=\(c.failed) timeouts=\(c.timeouts) passed=\(c.passed) entered=\(c.entered)")
    guard c.failed != 0 && c.timeouts > 0 else { fail("tiny spin limit did not fail", status: 1) }
    let redo = encode(); redo.commit(); _ = finish(redo)
    guard snap() == clean else { fail("whole-token redo changed state", status: 1) }
    print("STAYREDO same_bits=1")
    exit(0)
}
if mode == "list" { for d in listing { print(d.stage, d.name, d.groups) }; exit(0) }
let reps = Int(args[5])!, part = Int(args[6])!, parts = Int(args[7])!
let rest = Double(ProcessInfo.processInfo.environment["IX_REST"] ?? "") ?? 0
if mode != "pair" {  // both arms use the expert picks of the full step
    Cut.freeze = .record; let cb = encode(); cb.commit(); spent += finish(cb); Cut.freeze = .replay
}
for _ in 0..<12 { let cb = encode(); cb.commit(); spent += finish(cb) }  // bring the clock up
func med(_ x: [Double]) -> Double { let s = x.sorted(); return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2 }

/// Encode everything first, so that the GPU does not wait for the CPU between two steps.
func runLabeled(_ jobs: [(headMatrix: Bool, make: () -> MTLCommandBuffer)]) -> [Double] {
    var out: [Double] = []
    for batch in stride(from: 0, to: jobs.count, by: 16) {
        let slice = jobs[batch..<min(batch + 16, jobs.count)]
        let cbs = slice.map { $0.make() }
        for _ in 0..<2 { let cb = encode(); cb.commit(); spent += finish(cb) }
        for (i, cb) in cbs.enumerated() {
            cb.commit(); let t = finish(cb); spent += t; out.append(t)
            if slice[slice.startIndex + i].headMatrix { reportHeadMatrix(width: width, tokens: width, pos: start) }
        }
    }
    return out
}
func run(_ jobs: [() -> MTLCommandBuffer]) -> [Double] {
    runLabeled(jobs.map { (false, $0) })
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
    let report = names.contains("head-matrix") || names.contains("head-matrix-all")
    for (_, b) in zip(0..<4, 0...) { _ = b; let c = other(); c.commit(); spent += finish(c)
        guard state() == today else { fail("DIFFERENT outputs with \(args[8])", status: 1) }
        if report { reportHeadMatrix(width: width, tokens: width, pos: start) }
    }
    var ab: [Double] = [], ba: [Double] = [], full: [Double] = [], new: [Double] = []
    if rest > 0 {
        // One untimed stock warm step after each rest, then the pair back to back.
        for r in 0..<reps {
            Thread.sleep(forTimeInterval: rest)
            let warm = encode()
            warm.commit()
            spent += finish(warm)
            let base: () -> MTLCommandBuffer = { encode() }
            let cand: () -> MTLCommandBuffer = {
                Cut.variant = names; defer { Cut.variant = [] }; return encode()
            }
            let abOrder = r % 2 == 0
            let first = (abOrder ? base : cand)()
            let second = (abOrder ? cand : base)()
            first.commit()
            let t1 = finish(first)
            second.commit()
            let t2 = finish(second)
            spent += t1 + t2
            let (x, y) = abOrder ? (t1, t2) : (t2, t1)
            full.append(x); new.append(y)
            if abOrder { ab.append(x - y) } else { ba.append(x - y) }
        }
    } else {
        var jobs: [(headMatrix: Bool, make: () -> MTLCommandBuffer)] = []
        for r in 0..<reps {
            let base: (headMatrix: Bool, make: () -> MTLCommandBuffer) = (false, { encode() })
            let cand: (headMatrix: Bool, make: () -> MTLCommandBuffer) = (report, other)
            jobs += r % 2 == 0 ? [base, cand] : [cand, base]
        }
        let t = runLabeled(jobs)
        for r in 0..<reps {
            let (x, y) = r % 2 == 0 ? (t[2 * r], t[2 * r + 1]) : (t[2 * r + 1], t[2 * r])
            full.append(x); new.append(y)
            if r % 2 == 0 { ab.append(x - y) } else { ba.append(x - y) }
        }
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
