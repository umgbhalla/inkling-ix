// Clean stage split of one 256-token prompt step with the engine's own Profile mode.
// Mirrors hyperion Timeline: cap 2304, chunk 256, prompt.ids doubled, prime chunks before start, heads 1.
import Foundation
import Metal

@main enum StageSplit {
    static func die(_ s: String) -> Never { print("ERR", s); exit(1) }
    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        guard a.count >= 5 else { die("stage-split MODEL IDS LIBRARY START [CHUNK] [clean]") }
        let model = a[1], idsPath = a[2], library = a[3]
        guard let start = Int(a[4]) else { die("bad start") }
        let chunk = a.count > 5 ? (Int(a[5]) ?? 256) : 256
        let doProfile = a.count <= 6 || a[6] != "clean"
        guard chunk == 256 else { die("chunk must be 256") }
        let base = try! String(contentsOfFile: idsPath, encoding: .utf8)
            .split(whereSeparator: \.isWhitespace).map { Int($0)! }
        let ids = base + base
        guard start >= 0 && start + chunk <= 2304 && start + chunk <= ids.count else { die("range") }
        let engine = Engine(model: model, library: library, cap: 2304, chunk: 256)
        precondition(engine.chunk == 256)
        // Prime the text up to start, exactly as Timeline does (each chunk complete before next).
        for pos in stride(from: 0, to: start, by: 256) {
            let end = min(pos + 256, start)
            let cb = engine.step(pos: pos, prompt: ids[pos..<end], heads: 0)
            cb.commit(); cb.waitUntilCompleted()
            if let e = cb.error { die("prime GPU: \(e)") }
        }
        if doProfile { engine.profile = Profile(engine.device) }
        let cb = engine.step(pos: start, prompt: ids[start..<(start + 256)], heads: 1)
        cb.commit(); cb.waitUntilCompleted()
        if let e = cb.error { die("profile GPU: \(e)") }
        let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
        let tag = doProfile ? "STEP" : "CLEAN"
        print(String(format: "\(tag) start %d chunk %d prompt %d heads 1 cb_gpu_ms %.3f", start, chunk, base.count, gpu))
        if doProfile { engine.profile!.report() }
    }
}
