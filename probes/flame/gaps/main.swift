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
}

final class GapTrace {
    var retired: [Interval] = []
    var rounds: [Round] = []
    var promptCount = 0
    var promptGPU = 0.0, totalGPU = 0.0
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
}

func ids(_ file: String) throws -> [Int] {
    try String(contentsOfFile: file, encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
}

let args = CommandLine.arguments
guard args.count == 6, ["plain", "neural"].contains(args[1]) else { fail("gap plain|neural MODEL LIB PROMPT GOLD") }
let neural = args[1] == "neural"
let prompt = try ids(args[4]), gold = try ids(args[5])
let wanted = min(KVLayout.chunk, prompt.count)
let engine = Engine(model: args[2], library: args[3], cap: max(prompt.count + gold.count - 1, 64),
                    chunk: neural ? max(wanted, KVLayout.draft) : wanted, sampling: nil)
if neural {
    addDrafter(to: engine, library: args[3])
    guard engine.drafter != nil else { fail("missing drafter or head table") }
}
let writer = Writer(engine, chunk: min(wanted, engine.chunk), drafting: neural, stop: nil)
writer.read(prompt)
_ = writer.write(gold.count)
let answer = writer.text.tokens.dropFirst(prompt.count)
guard answer.elementsEqual(gold.prefix(answer.count)) else { fail("tokens differ from stock", status: 1) }
writer.trace.report(neural, answer.count)
