// Sampling cost of RedHat drafter guesses: generate target Gumbel trajectories and dump
// per-position drafter shortlist ids/unary logits/selector code. No engine edits.
import Foundation
import Metal
import CryptoKit

let SC_SEED: UInt32 = 12345
let SC_N = 128

@main enum SampleCost {
    static func die(_ s: String) -> Never { print("ERR", s); exit(1) }
    static func readIds(_ p: String) -> [Int] {
        let s = try! String(contentsOfFile: p, encoding: .utf8)
        return s.split(whereSeparator: \.isWhitespace).map { Int($0)! }
    }
    static func sha256(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }
    static func fileSize(_ p: String) -> Int64 {
        (try? FileManager.default.attributesOfItem(atPath: p)[.size] as? Int64) ?? 0
    }
    static func sample(_ ybuf: MTLBuffer, pos: Int, temp: Float, queue: MTLCommandQueue,
                       pipe: MTLComputePipelineState, wbuf: MTLBuffer, woff: Int,
                       scores: MTLBuffer) -> (UInt32, Int) {
        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pipe)
        enc.setBuffer(wbuf, offset: woff, index: 0)
        enc.setBuffer(ybuf, offset: 0, index: 1)
        enc.setBuffer(scores, offset: 0, index: 2)
        var K = UInt32(H), p = UInt32(pos), sd = SC_SEED
        var invT = Float(1.0) / temp, rows = UInt32(VOCAB)
        enc.setBytes(&K, length: 4, index: 3)
        enc.setBytes(&p, length: 4, index: 4)
        enc.setBytes(&sd, length: 4, index: 5)
        enc.setBytes(&invT, length: 4, index: 6)
        enc.setBytes(&rows, length: 4, index: 7)
        enc.dispatchThreadgroups(MTLSize(width: (VOCAB + 1) / 2, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        if let e = cb.error { die("sample GPU: \(e)") }
        let sp = scores.contents().bindMemory(to: Float.self, capacity: VOCAB)
        var best = -Float.infinity, bi = 0, bad = 0
        for i in 0..<VOCAB {
            let v = sp[i]
            if !v.isFinite { bad += 1; continue }
            if v > best { best = v; bi = i }
        }
        if best == -Float.infinity { die("no finite target score") }
        return (UInt32(bi), bad)
    }
    static func appendBytes<T>(_ d: inout Data, _ value: T) {
        var v = value
        withUnsafeBytes(of: &v) { d.append(contentsOf: $0) }
    }

    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        guard a.count >= 8 else { die("sample-cost MODEL LIBRARY DRAFTER ROUGH OUTDIR T PROMPT.ids...") }
        let model = a[1], library = a[2], drafterPath = a[3], roughPath = a[4], outDir = a[5]
        guard let temp = Float(a[6]), temp >= 0 else { die("bad T") }
        let promptPaths = Array(a[7...])
        let promptIds = promptPaths.map { readIds($0) }
        let maxP = promptIds.map(\.count).max()!
        guard maxP <= KVLayout.chunk else { die("prompt longer than chunk") }
        guard let device = MTLCreateSystemDefaultDevice() else { die("no Metal") }
        let engine = Engine(model: model, library: library, cap: maxP + SC_N + 16, chunk: KVLayout.chunk)
        guard engine.chunk == KVLayout.chunk else { die("chunk") }
        guard engine.headAvailable else { die("missing head table beside library") }
        let drafter = Drafter(path: drafterPath, rough: roughPath, engine: engine)
        engine.drafter = drafter
        guard let samplePipe = engine.pipes["head_baseline_final_stock"] else { die("missing head_baseline_final_stock") }
        guard let gumbelPipe = engine.pipes["probe_gumbel_slots"] else { die("missing probe_gumbel_slots") }
        let ybuf = device.makeBuffer(length: H * 4, options: .storageModeShared)!
        let scores = device.makeBuffer(length: VOCAB * 4, options: .storageModeShared)!
        let gidsBuf = device.makeBuffer(length: 7 * 16 * 4, options: .storageModeShared)!
        let goutBuf = device.makeBuffer(length: 7 * 16 * 4, options: .storageModeShared)!
        let unembedOff = engine.w["unembed.weight"]
        try? FileManager.default.createDirectory(atPath: outDir, withIntermediateDirectories: true)
        let genp = engine.generated.contents().bindMemory(to: UInt32.self, capacity: engine.cap)
        let tLabel: String
        if temp == 0 { tLabel = "0" } else if temp == 1 { tLabel = "1.0" } else { tLabel = String(format: "%g", temp) }
        for (pi, path) in promptPaths.enumerated() {
            let base = promptIds[pi], P = base.count
            let stem = URL(fileURLWithPath: path).deletingPathExtension().lastPathComponent
            // Reset state between texts.
            let cbClear = engine.clear(lane: 0)
            cbClear.commit(); cbClear.waitUntilCompleted()
            if let e = cbClear.error { die("clear GPU: \(e)") }
            drafter.reset()
            var traj = [UInt32](repeating: 0, count: P + SC_N)
            for i in 0..<P { traj[i] = UInt32(base[i]) }
            var cand = Data(); cand.reserveCapacity((SC_N - 1) * (7 * 16 * 4 * 4))
            var greedyRec = Data(); greedyRec.reserveCapacity((SC_N - 1) * 84)
            var diff = 0, nonfinite = 0, noiseMismatch = 0

            // Prompt chunk; heads=1 yields greedy next token and y for the last prompt token.
            let cbP = engine.step(pos: 0, prompt: base[0..<P], heads: 1)
            cbP.commit(); cbP.waitUntilCompleted()
            if let e = cbP.error { die("prompt GPU: \(e)") }
            let yLast = engine.finalState(P - 1)
            let ydst = ybuf.contents().bindMemory(to: Float.self, capacity: H)
            for i in 0..<H { ydst[i] = yLast[i] }
            let greedyFirst = genp[P - 1]
            var x = greedyFirst
            if temp > 0 {
                let (pick, bad) = sample(ybuf, pos: P, temp: temp, queue: engine.queue, pipe: samplePipe,
                                         wbuf: engine.w.buffer, woff: unembedOff, scores: scores)
                nonfinite += bad
                if pick != greedyFirst { diff += 1 }
                x = pick
            }
            traj[P] = x

            for n in P..<(P + SC_N - 1) {
                // Drafter at anchor x (token position n), context tokens 0..<n already processed.
                drafter.start(after: Int(x), at: n, temp: temp, seed: SC_SEED)
                let d = drafter.finish()
                let da = drafter.dumpA(), db = drafter.dumpB()
                precondition(da.ids.count == 7 * 16 && da.scores.count == 7 * 16)
                // Probe-independent check: sample_head's G equals drafter G on the same candidate ids.
                if temp > 0 {
                    da.ids.withUnsafeBytes { memcpy(gidsBuf.contents(), $0.baseAddress!, 7 * 16 * 4) }
                    let cbG = engine.queue.makeCommandBuffer()!
                    let eg = cbG.makeComputeCommandEncoder()!
                    eg.setComputePipelineState(gumbelPipe)
                    eg.setBuffer(gidsBuf, offset: 0, index: 0)
                    var bp = UInt32(n + 1), sd = SC_SEED
                    eg.setBytes(&bp, length: 4, index: 1)
                    eg.setBytes(&sd, length: 4, index: 2)
                    eg.setBuffer(goutBuf, offset: 0, index: 3)
                    eg.dispatchThreads(MTLSize(width: 7 * 16, height: 1, depth: 1),
                                       threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                    eg.endEncoding(); cbG.commit(); cbG.waitUntilCompleted()
                    if let e = cbG.error { die("gumbel GPU: \(e)") }
                    let gp = goutBuf.contents().bindMemory(to: Float.self, capacity: 7 * 16)
                    for i in 0..<(7 * 16) where gp[i].bitPattern != db.g[i].bitPattern { noiseMismatch += 1 }
                }
                da.ids.withUnsafeBytes { cand.append(contentsOf: $0) }
                da.scores.withUnsafeBytes { cand.append(contentsOf: $0) }
                db.scores.withUnsafeBytes { cand.append(contentsOf: $0) }
                db.g.withUnsafeBytes { cand.append(contentsOf: $0) }
                for j in 0..<7 { appendBytes(&greedyRec, UInt32(d.ids[j])) }
                for j in 0..<7 { appendBytes(&greedyRec, Float(d.confidence[j])) }
                if temp > 0 {
                    for j in 0..<7 { appendBytes(&greedyRec, UInt32(db.ids[j])) }
                } else {
                    for j in 0..<7 { appendBytes(&greedyRec, UInt32(d.ids[j])) }
                }

                // Target step for token x at position n; sample next token at position n+1.
                engine.setToken(Int(x))
                let cb = engine.step(pos: n, head: true)
                cb.commit(); cb.waitUntilCompleted()
                if let e = cb.error { die("step GPU at \(n): \(e)") }
                let greedyNext = genp[n]
                let y = engine.floats("y", H)
                memcpy(ybuf.contents(), y.baseAddress!, H * 4)
                var next = greedyNext
                if temp > 0 {
                    let (pick, bad) = sample(ybuf, pos: n + 1, temp: temp, queue: engine.queue, pipe: samplePipe,
                                             wbuf: engine.w.buffer, woff: unembedOff, scores: scores)
                    nonfinite += bad
                    if pick != greedyNext { diff += 1 }
                    next = pick
                }
                traj[n + 1] = next
                x = next
            }

            let tDir = outDir + "/T" + tLabel
            try? FileManager.default.createDirectory(atPath: tDir, withIntermediateDirectories: true)
            traj.withUnsafeBytes { try! Data($0).write(to: URL(fileURLWithPath: "\(tDir)/\(stem).traj")) }
            try! cand.write(to: URL(fileURLWithPath: "\(tDir)/\(stem).cand"))
            try! greedyRec.write(to: URL(fileURLWithPath: "\(tDir)/\(stem).greedy"))
            let info: [String: Any] = [
                "prompt": stem, "prompt_path": path, "prompt_tokens": P, "generated": SC_N,
                "T": Double(temp), "seed": Int(SC_SEED), "positions": SC_N - 1,
                "prompt_sha256": sha256(Data(base.map { String($0) + " " }.joined().utf8)),
                "sample_ne_greedy": diff, "nonfinite_scores": nonfinite, "noise_mismatch": noiseMismatch,
                "model": model, "model_size": fileSize(model),
                "drafter": drafterPath, "drafter_size": fileSize(drafterPath),
                "rough": roughPath, "rough_size": fileSize(roughPath),
                "layout": "cand record: ids[7][16] u32, unary[7][16] f32, code[7][256] f32; greedy record: ids[7] u32, conf[7] f32"
            ]
            let jd = try! JSONSerialization.data(withJSONObject: info, options: [.prettyPrinted, .sortedKeys])
            try! jd.write(to: URL(fileURLWithPath: "\(tDir)/\(stem).json"))
            if noiseMismatch != 0 { die("noise mismatch \(noiseMismatch)") }
            print("DONE \(stem) P=\(P) N=\(SC_N) T=\(tLabel) seed=\(SC_SEED) diff=\(diff) nonfinite=\(nonfinite) noiseMismatch=\(noiseMismatch)")
        }
    }
}
