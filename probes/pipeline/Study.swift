import Foundation
import Metal

func nowMS() -> Double { ProcessInfo.processInfo.systemUptime * 1000 }

struct Record: Encodable {
    let input, policy, exit: String
    let tail, depth, prompt, limit: Int
    let oracle, detail: Bool
    let stop: Int?
    let state: String?
    let promptMS, decodeMS: Double
    let counts: ScheduleCounts
    let times: Timings
    let ids: [Int]
}

@main enum Study {
    static func tokens(_ path: String) throws -> [Int] {
        let text = try String(contentsOfFile: path, encoding: .utf8)
        let ids = text.split(whereSeparator: \.isWhitespace).map { Int($0)! }
        precondition(!ids.isEmpty && ids.allSatisfy { (0..<VOCAB).contains($0) })
        return ids
    }

    static func main() throws {
        let args = CommandLine.arguments
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_SCRATCH"] != nil && env["IX_RUN"] != nil, "run via ixprobe")
        precondition(args.count == 9, "pipeline MODEL METALLIB INPUT COUNT POLICY EXIT COPY_LIMIT DRAFT_DEPTH")
        let plan = Plan(Policy(rawValue: args[5])!, Exit(rawValue: args[6])!,
                        tail: Int(args[7])!, draftDepth: Int(args[8])!)
        let prompt = try tokens(args[3]), count = Int(args[4])!
        let stop = env["IX_STOP"].map { Int($0)! }
        let detail = env["IX_DETAIL"] == "1"
        let oracle = try env["IX_ORACLE"].map { prompt + (try tokens($0)) }
        precondition(count > 0 && prompt.count + count - 1 <= 524_288)
        precondition(oracle == nil || oracle!.count >= prompt.count + count)
        let engine = Engine(model: args[1], library: args[2], cap: max(64, prompt.count + count - 1),
                            chunk: max(48, min(prompt.count, KVLayout.chunk)), lanes: plan.lanes)
        precondition(engine.headAvailable && engine.chunk >= KVLayout.draft)
        let overlay = plan.adapted ? Weights(env["IX_P1"]!, engine.device) : nil
        let carry = Carry(engine.device)
        var times = Timings()
        let begin = nowMS()
        let first = engine.prime(prompt, plan, overlay)
        let start = nowMS()
        var schedule = Schedule(plan: plan, prompt: prompt, first: first, count: count, stop: stop, oracle: oracle)
        while !schedule.done {
            autoreleasepool {
                let picks = engine.advance(schedule.sweep, plan, carry, overlay, detail: detail, timings: &times)
                schedule.finish(picks)
            }
        }
        let finish = nowMS()
        precondition(times.checkedTicks == schedule.counts.checkCalls)
        let state = detail ? engine.committedDigest(schedule.text.count - 1, firstLane: schedule.firstLane) : nil
        let record = Record(input: URL(fileURLWithPath: args[3]).lastPathComponent, policy: plan.policy.rawValue,
                            exit: plan.exit.rawValue, tail: plan.tail, depth: plan.draftDepth,
                            prompt: prompt.count, limit: count, oracle: oracle != nil, detail: detail, stop: stop,
                            state: state, promptMS: start-begin, decodeMS: finish-start, counts: schedule.counts, times: times,
                            ids: Array(schedule.text.dropFirst(prompt.count)))
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        print(String(decoding: try encoder.encode(record), as: UTF8.self))
    }
}
