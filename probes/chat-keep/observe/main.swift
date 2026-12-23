// Independent state check after the new prompt, outside all inference timers.
import Foundation
import CryptoKit
import Metal

func finish(_ cb: MTLCommandBuffer) {
    cb.waitUntilCompleted()
    if let error = cb.error { fatalError("GPU: \(error)") }
}

struct RowHash {
    private var hash = SHA256()
    private var bytes = 0

    mutating func take(_ source: MTLBuffer, _ offset: Int, _ length: Int) {
        precondition(offset >= 0 && length > 0 && offset + length <= source.length)
        let span = UnsafeRawBufferPointer(start: source.contents() + offset, count: length)
        hash.update(bufferPointer: span)
        bytes += length
    }

    mutating func ring(_ source: MTLBuffer, _ offset: Int, _ stride: Int, _ rows: Int, _ start: Int, _ end: Int) {
        precondition(0 <= start && start < end && end - start <= rows)
        var pos = start
        while pos < end {
            let n = min(rows - pos % rows, end - pos)
            take(source, offset + (pos % rows) * stride, n * stride)
            pos += n
        }
    }

    mutating func done() -> String {
        let digest = hash.finalize().map { String(format: "%02x", $0) }.joined()
        return "\(bytes):\(digest)"
    }
}

struct Scenario: Decodable {
    var mode: String
    var capacity: Int
    var prompt: [Int]
    var answer: [Int]
    var question: [Int]
    var cuts: [Int]
    var expected: [Int]
    var count: Int
}

let args = CommandLine.arguments
precondition(args.count == 3 && ProcessInfo.processInfo.environment["IX_SCRATCH"] != nil)
let input = try! Data(contentsOf: URL(fileURLWithPath: args[2]))
let sample = try! JSONDecoder().decode(Scenario.self, from: input)
let folder = URL(fileURLWithPath: args[0]).deletingLastPathComponent()
let library = folder.appendingPathComponent("ix.metallib").path
let engine = Engine(model: args[1], library: library, cap: sample.capacity, chunk: KVLayout.chunk)
let neural = ["fresh", "redhat"].contains(sample.mode)
if neural {
    addDrafter(to: engine, library: library)
    precondition(engine.drafter?.shape.layers == 3 && engine.drafter?.shape.window == 1024)
}
precondition((engine.drafter != nil) == neural)
let drafting = ["copy", "redhat"].contains(sample.mode)
let writer = Writer(engine, chunk: engine.chunk, drafting: drafting, stop: sample.answer.last!)
let prefix = sample.prompt + sample.answer + sample.question
precondition(sample.capacity > prefix.count && !sample.question.isEmpty)
precondition(["fresh", "plain", "copy", "redhat"].contains(sample.mode))
var report: [String: Any] = ["mode": sample.mode, "chunk": writer.chunk, "capacity": engine.cap]

func nextPick(_ n: Int) -> Int {
    precondition(n > 0 && n <= engine.cap)
    return Int(engine.generated.contents().bindMemory(to: UInt32.self, capacity: engine.cap)[n - 1])
}

if sample.mode == "fresh" {
    // Draft taps are present for the final comparison. This writer takes no guesses.
    writer.read(prefix)
} else {
    writer.read(sample.prompt)
    var seen: [Int] = []
    var resumed: [Int] = []
    for n in sample.cuts {
        let result = writer.write(n) { seen += $0 }
        precondition(result == .count)
        writer.read([])
        resumed.append(nextPick(writer.text.tokens.count))
        precondition(resumed.last == sample.answer[seen.count])
    }
    let result = writer.write(sample.answer.count - seen.count + 12) { seen += $0 }
    precondition(result == .stop && seen == sample.answer)
    precondition(writer.text.tokens == sample.prompt + sample.answer)
    report["resumed"] = resumed
    report["before"] = engine.targetRows(through: writer.text.tokens.count - 1)
    writer.read(sample.question)
}

precondition(writer.text.tokens == prefix && writer.text.prompt == prefix.count)
let first = nextPick(prefix.count)
precondition(first == sample.expected.first)
report["first"] = first
report["prompt"] = engine.targetRows(through: prefix.count)
var answer: [Int] = []
let result = writer.write(sample.count) { answer += $0 }
precondition(answer == sample.expected && writer.text.tokens == prefix + answer)
precondition(result == (answer.last == sample.answer.last ? .stop : .count))
report["ids"] = answer
// The final output is the next input. Only earlier positions are committed.
let cursor = writer.text.tokens.count - 1
report["cursor"] = cursor
report["committed"] = engine.targetRows(through: cursor)
if let draft = engine.drafter {
    // Normalize only after the last observed token. No draft calls are inserted
    // into the measured policy and no stored target rows are changed.
    report["pending"] = cursor - draft.ready
    if let cb = draft.catchUp(to: cursor) { finish(cb) }
    report["draft"] = draft.draftRows(through: cursor)
    draft.start(after: answer.last!, at: cursor)
    let guesses = draft.finish()
    precondition(guesses.ids.count == 7 && guesses.confidence.allSatisfy { $0.isFinite })
    report["guesses"] = guesses.ids
    report["confidence_bits"] = guesses.confidence.map { $0.bitPattern }
}
let data = try! JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
print("STATE", String(decoding: data, as: UTF8.self))
