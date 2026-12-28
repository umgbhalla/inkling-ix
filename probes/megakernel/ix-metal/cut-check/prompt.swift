// Prompt-step pairs in cut-check: stock vs tile/chunk candidate, same bits.
//   prompt MODEL IDS_FILE WIDTH REPS POS NAMES...
// width is the candidate step size (256 for prompt-tile64, 512 for chunk512).
// Stock runs in chunks of IX_STOCK_CHUNK (default WIDTH) so chunk512 compares
// one 512 step against two 256 steps. Positions are 0 and 9728 on far10k.ids.
import Foundation
import Metal

func fail(_ m: String, status: Int32 = 2) -> Never { print(m); exit(status) }

struct Region { let ptr: UnsafeMutableRawPointer; let length: Int }
struct Run { let ms: Double; let residual: [Data] }

@main
struct PromptMain {
    static func main() {
        setbuf(stdout, nil)
        let env = ProcessInfo.processInfo.environment
        let args = CommandLine.arguments
        guard args.count == 7 else { fail("usage: prompt MODEL IDS_FILE WIDTH REPS POS NAMES") }
        let library = URL(fileURLWithPath: env["IX_LIB"]!).path
        let ids = try! String(contentsOfFile: args[2], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
        let width = Int(args[3])!, reps = Int(args[4])!, pos = Int(args[5])!
        let names = Set(args[6].split(separator: ",").map(String.init))
        let stockChunk = Int(env["IX_STOCK_CHUNK"] ?? "") ?? width
        guard width > 0, reps > 0, pos >= 0, pos + width <= ids.count else { fail("bad prompt range") }
        let rest = Double(env["IX_REST"] ?? "") ?? 3.0
        let read = Int(env["CUT_READ"] ?? "") ?? min(pos, 256)
        let cap = max(11000, ids.count + 64)
        let engine = Engine(model: args[1], library: library, cap: cap, chunk: width, sampling: nil)
        guard engine.chunk == width else { fail("engine chunk \(engine.chunk) != \(width)") }
        func finish(_ cb: MTLCommandBuffer) -> Double {
            cb.waitUntilCompleted()
            if let e = cb.error { fail("GPU error: \(e)", status: 1) }
            return (cb.gpuEndTime - cb.gpuStartTime) * 1e3
        }
        var burst = 0.0
        func account(_ ms: Double) {
            burst += ms / 1e3
            guard burst < 4.0 else { fail("GPU burst \(burst) s exceeded", status: 1) }
        }
        func restNow() {
            if rest > 0 { Thread.sleep(forTimeInterval: rest) }
            burst = 0
        }
        // Prefix tokens before pos. Older cache rows are not needed for the gemm cost or same-bits check.
        if pos > 0 {
            var at = max(0, pos - read)
            while at < pos {
                let end = min(engine.chunk, pos - at) + at
                let cb = engine.step(pos: at, prompt: ids[at..<end], heads: 0, reading: true)
                Cut.variant = []
                cb.commit(); account(finish(cb))
                at = end
            }
        }
        // The new KV rows and the conv history are the state a step writes that the next step reads.
        var regions: [Region] = [Region(ptr: engine.history.contents(), length: engine.history.length)]
        for v in 0..<engine.kv.starts.count {
            let start = engine.kv.offset(visit: v, pos: pos)
            let end = engine.kv.offset(visit: v, pos: pos + width - 1)
            guard end - start == (width - 1) * KVLayout.rowBytes else { fail("wrapped KV region at \(pos)") }
            let bytes = width * KVLayout.rowBytes
            for b in [engine.keys, engine.values] {
                regions.append(Region(ptr: b.contents().advanced(by: start), length: bytes))
            }
        }
        func snapshot() -> [Data] { regions.map { Data(bytes: $0.ptr, count: $0.length) } }
        func restore(_ saved: [Data]) {
            for (r, d) in zip(regions, saved) {
                _ = d.withUnsafeBytes { memcpy(r.ptr, $0.baseAddress!, r.length) }
            }
        }
        func matches(_ saved: [Data]) -> Bool {
            for (r, d) in zip(regions, saved) {
                let ok = d.withUnsafeBytes { memcmp($0.baseAddress!, r.ptr, r.length) == 0 }
                if !ok { return false }
            }
            return true
        }
        let initial = snapshot()
        func residual() -> [Data] { (0..<width).map { Data(bytes: engine.labResidual($0), count: H * 4) } }
        func arm(_ variant: Set<String>, chunk: Int) -> Run {
            var ms = 0.0
            var rows: [Data] = []
            var at = pos
            let end = pos + width
            while at < end {
                let len = min(chunk, end - at)
                Cut.variant = variant
                let cb = engine.step(pos: at, prompt: ids[at..<at + len], heads: 0, reading: true)
                Cut.variant = []
                cb.commit()
                let t = finish(cb)
                account(t)
                ms += t
                for i in 0..<len { rows.append(Data(bytes: engine.labResidual(i), count: H * 4)) }
                at += len
            }
            return Run(ms: ms, residual: rows)
        }
        func check(_ run: Run, _ refRegions: [Data], _ refResidual: [Data], _ tag: String) {
            guard run.residual == refResidual, matches(refRegions) else { fail("DIFFERENT \(tag) at \(pos)") }
        }
        func med(_ xs: [Double]) -> Double {
            let s = xs.sorted()
            return s.count % 2 == 1 ? s[s.count / 2] : (s[s.count / 2 - 1] + s[s.count / 2]) / 2
        }
        var refRegions: [Data]? = nil, refResidual: [Data]? = nil
        var ab: [Double] = [], ba: [Double] = [], stockMs: [Double] = [], candMs: [Double] = []
        for r in 0..<reps {
            restNow()
            restore(initial)
            let warm = arm([], chunk: stockChunk)
            let warmRegions = snapshot()
            if let rr = refRegions, let rd = refResidual {
                check(warm, rr, rd, "warm")
            } else {
                refRegions = warmRegions; refResidual = warm.residual
            }
            let rr = refRegions!, rd = refResidual!
            let abOrder = r % 2 == 0
            restore(initial)
            let first = arm(abOrder ? [] : names, chunk: abOrder ? stockChunk : width)
            check(first, rr, rd, abOrder ? "stock" : args[6])
            restore(initial)
            let second = arm(abOrder ? names : [], chunk: abOrder ? width : stockChunk)
            check(second, rr, rd, abOrder ? args[6] : "stock")
            let stock = abOrder ? first.ms : second.ms
            let cand = abOrder ? second.ms : first.ms
            stockMs.append(stock); candMs.append(cand)
            let saved = stock - cand
            if abOrder { ab.append(saved) } else { ba.append(saved) }
            print(String(format: "PAIR %@ pos=%d width=%d order=%@ stock_ms=%.3f cand_ms=%.3f saved_ms=%.3f per256_saved=%.3f same_bits=1",
                         args[6], pos, width, abOrder ? "AB" : "BA", stock, cand, saved, saved * 256.0 / Double(width)))
        }
        guard !ab.isEmpty || !ba.isEmpty else { fail("no pairs") }
        print(String(format: "PAIR_MEDIAN %@ pos=%d width=%d reps=%d stock_ms=%.3f cand_ms=%.3f AB_saved=%.3f BA_saved=%.3f per256_saved=%.3f same_bits=1",
                     args[6], pos, width, reps, med(stockMs), med(candMs), med(ab), med(ba), med(ab + ba) * 256.0 / Double(width)))
    }
}
