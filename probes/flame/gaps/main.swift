import Foundation
import Metal

func fail(_ message: String, status: Int32 = 2) -> Never {
    print(message)
    exit(status)
}

func finish(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error: \(e)", status: 1) }
}

struct Interval {
    let start, end: Double
    init(_ cb: MTLCommandBuffer) {
        start = cb.gpuStartTime
        end = cb.gpuEndTime
        precondition(start > 0 && end > start)
    }
}

struct Round {
    let pos, k, accepted: Int
    let prepared: Bool
    let draft: Interval
    let cpuMS: Double
    let index: Int
    let deferred: Bool
    let wallMS: Double
}

final class GapTrace {
    var retired: [Interval] = []
    var rounds: [Round] = []
    var promptCount = 0
    var promptGPU = 0.0, totalGPU = 0.0
    var longRun = false, copies = 0
    var restSeconds = 0.0
    func rest(_ seconds: Double) {
        let begin = ProcessInfo.processInfo.systemUptime
        Thread.sleep(forTimeInterval: seconds)
        restSeconds += ProcessInfo.processInfo.systemUptime - begin
    }
    init() {
        retired.reserveCapacity(160)
        rounds.reserveCapacity(160)
    }

    func report(_ neural: Bool, _ count: Int) {
        guard totalGPU < 2 else { fail("burst exceeded GPU budget") }
        print("[M] gpu_ms=\(1000 * totalGPU) tokens=\(count) exact=1 rounds=\(rounds.count)")
        if !neural {
            guard count == 129 && retired.count == promptCount + 128 else { fail("incomplete plain run") }
            print("step,previous_end_s,start_s,end_s,gap_ms")
            for i in promptCount..<retired.count {
                let prev = retired[i - 1].end, current = retired[i]
                print("\(i - promptCount),\(prev),\(current.start),\(current.end),\((current.start - prev) * 1000)")
            }
            return
        }
        print("round,pos,k,accepted,kept,prepared,cpu_start_ms,draft_start_s,draft_end_s,check_start_s,check_end_s,next_draft_start_s,next_draft_end_s,next_check_start_s,check_to_draft_ms,draft_to_check_ms,next_draft_to_check_ms,round_ms")
        for (i, r) in rounds.enumerated() {
            let c = retired[r.index]
            var fields = [String(i), String(r.pos), String(r.k), String(r.accepted), String(r.accepted + 1),
                          r.prepared ? "1" : "0", String(r.cpuMS), String(r.draft.start), String(r.draft.end),
                          String(c.start), String(c.end)]
            let wait = String((c.start - r.draft.end) * 1000)
            if i + 1 < rounds.count, rounds[i+1].index == r.index + 1 {
                let next = rounds[i+1], d = next.draft, target = retired[next.index]
                precondition(next.pos == r.pos + r.accepted + 1)
                fields += [String(d.start), String(d.end), String(target.start), String((d.start - c.end) * 1000),
                           wait, String((target.start - d.end) * 1000), String((target.start - c.start) * 1000)]
            } else {
                fields += ["", "", "", "", wait, "", ""]
            }
            print(fields.joined(separator: ","))
        }
    }

    func reportLong(neural: Bool, read: Double, write: Double, answer: [Int], matched: Int) {
        let gpu = totalGPU - promptGPU
        guard gpu > 0 && gpu < 2 else { fail("decode exceeded GPU budget") }
        guard neural ? rounds.count == 10 : retired.count == promptCount + 10 else { fail("incomplete rounds") }
        print("[M] prompt_gpu_s=\(promptGPU) ttft_wall_s=\(read) ttft_excluding_rests_s=\(read - restSeconds) rests_s=\(restSeconds)")
        print("[M] generated=\(answer.count) verified_prefix=\(matched) copies=\(copies) decode_gpu_ms=\(gpu * 1000) decode_wall_ms=\(write * 1000)")
        print(answer.map(String.init).joined(separator: " "))
        if !neural {
            print("step,pos,gpu_ms")
            for i in 0..<10 {
                let step = retired[promptCount+i]
                print("\(i+1),\(10000+i),\((step.end-step.start)*1000)")
            }
            return
        }
        print("round,pos,k,accepted,kept,draft_ms,gap_ms,check_ms,wall_ms,prepared,deferred,generated")
        for (i, r) in rounds.enumerated() {
            let c = retired[r.index]
            let gap = (c.start - r.draft.end) * 1000
            let draft = (r.draft.end - r.draft.start) * 1000, check = (c.end - c.start) * 1000
            guard gap >= 0 && r.wallMS + 0.1 >= draft + gap + check else { fail("inconsistent timestamps") }
            let kept = r.accepted + 1
            print("\(i+1),\(r.pos),\(r.k),\(r.accepted),\(kept),\(draft),\(gap),\(check),\(r.wallMS),\(r.prepared ? 1 : 0),\(r.deferred ? 1 : 0),\(r.pos + 1 - 10000 + kept)")
        }
    }
}

func ids(_ file: String) throws -> [Int] {
    try String(contentsOfFile: file, encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
}

let args = CommandLine.arguments
guard args.count == 6, ["plain", "neural", "long", "long-plain"].contains(args[1]) else { fail("gap plain|neural|long|long-plain MODEL LIB PROMPT GOLD") }
let longRun = args[1].hasPrefix("long")
let neural = args[1] == "neural" || args[1] == "long"
let prompt = try ids(args[4]), gold = try ids(args[5])
let wanted = min(KVLayout.chunk, prompt.count)
let engine = Engine(model: args[2], library: args[3], cap: longRun ? 11000 : max(prompt.count + gold.count - 1, 64),
                    chunk: neural ? max(wanted, KVLayout.draft) : wanted, sampling: nil)
if neural {
    addDrafter(to: engine, library: args[3])
    guard engine.drafter != nil else { fail("missing drafter or head table") }
}
let writer = Writer(engine, chunk: min(wanted, engine.chunk), drafting: neural, stop: nil)
if longRun {
    guard prompt.count == 10000, gold.count >= 48,
          let rest = ProcessInfo.processInfo.environment["IX_REST"].flatMap(Double.init),
          rest >= 3 && rest.isFinite else { fail("expected 10000 prompt IDs, 48 reference IDs and IX_REST >= 3") }
    writer.trace.longRun = true
    let start = ProcessInfo.processInfo.systemUptime
    writer.read(prompt)
    let read = ProcessInfo.processInfo.systemUptime - start
    // The first pick is ready. Separate the final prompt burst from decode.
    Thread.sleep(forTimeInterval: rest)
    let begin = ProcessInfo.processInfo.systemUptime
    _ = writer.write(neural ? 257 : 11)
    let write = ProcessInfo.processInfo.systemUptime - begin
    let answer = Array(writer.text.tokens.dropFirst(prompt.count))
    let n = min(answer.count, gold.count)
    guard answer.prefix(n).elementsEqual(gold.prefix(n)) else { fail("tokens differ from stock", status: 1) }
    writer.trace.reportLong(neural: neural, read: read, write: write, answer: answer, matched: n)
} else {
    writer.read(prompt)
    _ = writer.write(gold.count)
    let answer = writer.text.tokens.dropFirst(prompt.count)
    guard answer.elementsEqual(gold.prefix(answer.count)) else { fail("tokens differ from stock", status: 1) }
    writer.trace.report(neural, answer.count)
}
