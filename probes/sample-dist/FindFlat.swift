// Find the real hidden state among the 14 recorded Instruct T=0 answers with the most ids
// satisfying 20000 * p(id | state, T=0.7) >= 5. Rule fixed by ix-opus #1113.
import Foundation
import Metal

let FH = 2304, FVOCAB = 200058, FCAP = 16384
struct FFallbackArgs { var cols: UInt32; var cap: UInt32 }

@main enum FindFlat {
    static func die(_ s: String) -> Never { print("ERR", s); exit(1) }
    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        guard a.count == 5 else { die("find-flat MODEL LIB HIDDEN_DIR PROMPT_DIR") }
        let model = a[1], libPath = a[2], hiddenDir = a[3], promptDir = a[4]
        let stems = ["he0","he1","he2","he3","mt121","mt122","mt123","mt124","mt125","mt126","mt127","mt128","mt129","mt130"]
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { die("no Metal") }
        let w = Weights(model, device)
        let lib = try! device.makeLibrary(URL: URL(fileURLWithPath: libPath))
        guard let fn = lib.makeFunction(name: "head_full_fallback") else { die("missing head_full_fallback") }
        let pipe = try! device.makeComputePipelineState(function: fn)
        let ybuf = device.makeBuffer(length: FH * 4, options: .storageModeShared)!
        let logits = device.makeBuffer(length: FVOCAB * 4, options: .storageModeShared)!
        let ctrl = device.makeBuffer(length: 80, options: .storageModeShared)!
        let cp = ctrl.contents().bindMemory(to: UInt32.self, capacity: 20)
        for i in 0..<20 { cp[i] = 0 }; cp[1] = 1; cp[2] = 1; cp[3] = 1
        let wbuf = w.buffer, woff = w["unembed.weight"]
        let logp = logits.contents().bindMemory(to: Float.self, capacity: FVOCAB)
        let yp = ybuf.contents().bindMemory(to: Float.self, capacity: FH)
        var bestCount = -1, bestStem = "", bestPos = -1, bestP = 0
        for stem in stems {
            let promptWords = try! String(contentsOfFile: "\(promptDir)/\(stem).ids", encoding: .utf8).split(whereSeparator: \.isWhitespace)
            let P = promptWords.count
            let hData = try! Data(contentsOf: URL(fileURLWithPath: "\(hiddenDir)/\(stem).hidden"))
            let rows = hData.count / (FH * 4)
            guard rows == P + 128 else { die("hidden rows \(rows) != \(P+128) for \(stem)") }
            var stemBest = -1, stemPos = -1
            hData.withUnsafeBytes { raw in
                let hp = raw.bindMemory(to: Float.self)
                for pos in P..<(P + 128) {
                    for i in 0..<FH { yp[i] = hp[pos * FH + i] }
                    let cb = queue.makeCommandBuffer()!
                    let e = cb.makeComputeCommandEncoder()!
                    e.setComputePipelineState(pipe)
                    e.setBuffer(wbuf, offset: woff, index: 0); e.setBuffer(ybuf, offset: 0, index: 1)
                    e.setBuffer(logits, offset: 0, index: 2); e.setBuffer(ctrl, offset: 0, index: 3)
                    var args = FFallbackArgs(cols: UInt32(FH), cap: UInt32(FCAP))
                    e.setBytes(&args, length: MemoryLayout<FFallbackArgs>.size, index: 4)
                    e.dispatchThreadgroups(MTLSize(width: FVOCAB, height: 1, depth: 1),
                                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
                    if let er = cb.error { die("GPU: \(er)") }
                    var s = [Double](repeating: 0, count: FVOCAB)
                    var mx = -Double.infinity
                    for i in 0..<FVOCAB {
                        let l = Double(logp[i])
                        let v = 30.0 * tanh(l / 30.0) / 0.7
                        s[i] = v
                        if v > mx { mx = v }
                    }
                    var sum = 0.0
                    for i in 0..<FVOCAB { sum += exp(s[i] - mx) }
                    let lse = mx + log(sum)
                    let thr = lse + log(5.0 / 20000.0)
                    var cnt = 0
                    for i in 0..<FVOCAB where s[i] >= thr { cnt += 1 }
                    if cnt > stemBest { stemBest = cnt; stemPos = pos }
                }
            }
            print("PROMPT \(stem) P=\(P) best_pos=\(stemPos) answer_offset=\(stemPos-P) count=\(stemBest)")
            if stemBest > bestCount { bestCount = stemBest; bestStem = stem; bestPos = stemPos; bestP = P }
        }
        print("BEST \(bestStem) P=\(bestP) pos=\(bestPos) answer_offset=\(bestPos-bestP) count=\(bestCount)")
    }
}
