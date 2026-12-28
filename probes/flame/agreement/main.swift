// A fixed prompt, GPU-fed decode and a multi-head check in the same engine.
import CryptoKit
import Foundation
import Metal

func fail(_ message: String) -> Never { print(message); exit(1) }

let args = CommandLine.arguments
guard args.count == 4 else { fail("usage: agreement MODEL LIB CHAT_IDS") }
let prompt = try String(contentsOfFile: args[3], encoding: .utf8)
    .split(whereSeparator: \.isWhitespace).map { Int($0)! }
guard (8...64).contains(prompt.count) else { fail("expected a short prompt") }
let decode = 16, width = 8, repeats = 100
let end = prompt.count + decode
let engine = Engine(model: args[1], library: args[2], cap: end + width, chunk: prompt.count, sampling: nil)
guard engine.headAvailable else { fail("missing head data") }

var burst = 0.0, largest = 0.0, rests = 0, total = 0.0
func run(_ cb: MTLCommandBuffer) {
    if burst >= 1.20 {
        Thread.sleep(forTimeInterval: 3)
        burst = 0
        rests += 1
    }
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error \(e)") }
    let elapsed = cb.gpuEndTime - cb.gpuStartTime
    guard elapsed > 0 else { fail("missing GPU timestamps") }
    burst += elapsed
    total += elapsed
    largest = max(largest, burst)
    if burst >= 2 { fail("GPU burst too long") }
}

func digest(_ b: MTLBuffer) -> Data {
    var h = SHA256()
    h.update(bufferPointer: UnsafeRawBufferPointer(start: b.contents(), count: b.length))
    return Data(h.finalize())
}

func recordHidden(_ h: inout SHA256, _ row: Int) {
    let values = UnsafeBufferPointer(rebasing: engine.finalState(row))
    h.update(bufferPointer: UnsafeRawBufferPointer(values))
}

let buffers = [("keys", engine.keys), ("values", engine.values), ("history", engine.history)]
let picks = engine.generated.contents().assumingMemoryBound(to: UInt32.self)
var hashes = [String: Set<Data>]()
func record(_ name: String, _ digest: Data, _ iteration: Int) {
    let before = hashes[name]?.count ?? 0
    if hashes[name, default: []].insert(digest).inserted && before > 0 {
        print("[M] different \(name) at run \(iteration)")
    }
}

for iteration in 1...repeats {
    autoreleasepool {
        // Clear unused rows too, since we hash the entire allocation.
        for (_, b) in buffers { memset(b.contents(), 0, b.length) }
        memset(engine.generated.contents(), 0xff, engine.generated.length)
        engine.setToken(0)
        var h = SHA256()
        run(engine.step(pos: 0, prompt: prompt[...], heads: 1))
        recordHidden(&h, prompt.count - 1)
        for pos in prompt.count..<end {
            run(engine.step(pos: pos, head: true))
            recordHidden(&h, 0)
        }
        for (name, b) in buffers { record("decode_" + name, digest(b), iteration) }
        // Use the real next token and the same seven proposed tokens each time.
        let check = [Int(picks[end - 1])] + Array(prompt.prefix(width - 1))
        run(engine.step(pos: end, prompt: check[...], heads: width))
        for row in 0..<width { recordHidden(&h, row) }
        for i in (prompt.count - 1)..<(end + width) {
            guard picks[i] < UInt32(VOCAB) else { fail("invalid pick at \(i)") }
        }
        for (name, b) in buffers { record(name, digest(b), iteration) }
        record("picks", digest(engine.generated), iteration)
        record("final_state", Data(h.finalize()), iteration)
    }
}
print("[M] runs=\(repeats) prompt=\(prompt.count) decode=\(decode) check=\(width) gpu_s=\(total) max_burst_s=\(largest) rests=\(rests)")
for name in hashes.keys.sorted() { print("[M] \(name) distinct=\(hashes[name]!.count)") }
guard hashes.count == 8, hashes.values.allSatisfy({ $0.count == 1 }) else { fail("self-agreement failed") }
