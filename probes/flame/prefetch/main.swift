// A read-only observer of the stock onVisit hook. One complete text per prompt command.
import Foundation
import Metal

let args = CommandLine.arguments
guard args.count == 5 else { fatalError("trace MODEL METALLIB IDS OUT") }
let tokens = try String(contentsOfFile: args[3], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
let n = tokens.count
precondition(n == 128 && tokens.allSatisfy { (0..<VOCAB).contains($0) })
let engine = Engine(model: args[1], library: args[2], cap: n, chunk: n)
precondition(engine.chunk == n)
var output = Data()
output.reserveCapacity(48 * n * (32 + 4 * H))
var gpu = 0.0, visits = 0
func account(_ cb: MTLCommandBuffer) {
    precondition(cb.status == .completed && cb.error == nil)
    gpu += cb.gpuEndTime - cb.gpuStartTime
    precondition(gpu < 2)
}
engine.onVisit = { visit, partial in
    precondition(visit == visits)
    account(engine.observedBuffer)
    visits += 1
    // IDs are uint32. Both residual and normalized router input are BF16 in float storage.
    for t in 0..<n {
        let off = engine.observedStride * t
        let ids = engine.at("ids")
        output.append((ids.0.contents() + ids.1 + off).assumingMemoryBound(to: UInt8.self), count: 32)
        for ref in [engine.at("R", partial * H), engine.at("moe_x")] {
            let p = (ref.0.contents() + ref.1 + off).assumingMemoryBound(to: UInt32.self)
            let start = output.count
            output.count += 2 * H
            output.withUnsafeMutableBytes { bytes in
                let words = (bytes.baseAddress! + start).assumingMemoryBound(to: UInt16.self)
                for i in 0..<H {
                    precondition(p[i] & 65535 == 0)
                    words[i] = UInt16(p[i] >> 16)
                }
            }
        }
    }
}
let tail = engine.step(pos: 0, prompt: tokens[...], heads: 0)
tail.commit()
tail.waitUntilCompleted()
account(tail)
precondition(visits == 48 && output.count == visits * n * (32 + 4 * H))
try output.write(to: URL(fileURLWithPath: args[4]), options: .atomic)
print("[M] visits=\(visits) tokens=\(n) bytes=\(output.count) gpu_budget_s=\(gpu)")
