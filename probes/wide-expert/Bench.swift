// Grouped vs interleaved expert tile ordering probe (main 32-row rowpair + thin kernels).
// Capture mode records real routes (expert ids) for 2048 tokens of a Base prompt in 8x256 chunks.
// Run mode replays the same tiles and output placement in grouped or interleaved-by-expert order.
import Foundation
import Metal
import CryptoKit

let WH = 2304, WSLOTS = 8, TOKENS_MAX = 2048, VISITS = 48
let visitLayer: [Int] = Array(0..<6) + Array(repeating: Array(6..<18), count: 3).flatMap { $0 } + Array(18..<24)

struct WTile { var expert: UInt32; var count: UInt32; var item: [UInt32] }
struct WTileArgs { var cols: UInt32; var perSlot: UInt32; var stride: UInt32 }
func die(_ s: String) -> Never { print("ERR", s); exit(1) }
func readIds(_ p: String) -> [Int] {
    let s = try! String(contentsOfFile: p, encoding: .utf8)
    return s.split(whereSeparator: \.isWhitespace).map { Int($0)! }
}
func loadRoutes(_ p: String) -> [UInt32] {
    let d = try! Data(contentsOf: URL(fileURLWithPath: p))
    precondition(d.count == VISITS * TOKENS_MAX * WSLOTS * 4)
    return d.withUnsafeBytes { Array($0.bindMemory(to: UInt32.self)) }
}

@main enum WideProbe {
    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        precondition(a.count >= 6, "wide-probe MODEL PROMPT LIBRARY capture OUT | run ROUTES T ORDER")
        let model = a[1], promptPath = a[2], library = a[3], mode = a[4]
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { die("no Metal") }
        if mode == "capture" {
            let outPath = a[5]
            var prompt = readIds(promptPath)
            precondition(prompt.count >= TOKENS_MAX)
            prompt = Array(prompt.prefix(TOKENS_MAX))
            let engine = Engine(model: model, library: library, cap: TOKENS_MAX, chunk: 256)
            precondition(engine.chunk == 256)
            let padded = (engine.chunk + 15) / 16 * 16
            let stride = engine.scratch.length / padded
            let idsOff = engine.at("ids").1
            let routes = UnsafeMutablePointer<UInt32>.allocate(capacity: VISITS * TOKENS_MAX * WSLOTS)
            routes.initialize(repeating: 0, count: VISITS * TOKENS_MAX * WSLOTS)
            var chunkStart = 0
            while chunkStart < TOKENS_MAX {
                let n = min(256, TOKENS_MAX - chunkStart)
                engine.onVisit = { v, _ in
                    let base = engine.scratch.contents().advanced(by: idsOff)
                    for t in 0..<n {
                        let src = base.advanced(by: t * stride)
                        let dst = routes + ((v * TOKENS_MAX + chunkStart + t) * WSLOTS)
                        memcpy(dst, src, WSLOTS * 4)
                    }
                }
                let cb = engine.step(pos: chunkStart, prompt: prompt[chunkStart..<(chunkStart + n)], heads: 0)
                cb.commit(); cb.waitUntilCompleted()
                if let e = cb.error { die("capture GPU: \(e)") }
                engine.onVisit = nil
                chunkStart += n
            }
            let data = Data(bytes: routes, count: VISITS * TOKENS_MAX * WSLOTS * 4)
            try! data.write(to: URL(fileURLWithPath: outPath))
            print("CAPTURED", outPath, data.count)
            routes.deallocate()
            return
        }
        guard mode == "run", a.count >= 8 else { die("bad mode") }
        let routes = loadRoutes(a[5])
        let T = Int(a[6])!, order = a[7]
        let arm = a.count > 8 ? a[8] : "control"
        precondition([256, 512, 1024, 2048].contains(T) && (order == "grouped" || order == "interleaved"))
        precondition(["control", "unpack", "partial", "arith"].contains(arm))
        let lib = try! device.makeLibrary(URL: URL(fileURLWithPath: library))
        func pipe(_ name: String) -> MTLComputePipelineState {
            guard let f = lib.makeFunction(name: name) else { die("missing \(name)") }
            return try! device.makeComputePipelineState(function: f)
        }
        let sharedScale = "rowpair_nvfp4_16_scale"
        let nv16 = lib.functionNames.contains(sharedScale) ? sharedScale : "rowpair_nvfp4_16"
        let names = [nv16, "rowpair_nvfp4_8", "rowpair_mxfp8_16", "rowpair_mxfp8_8",
                     "expert_nvfp4_4", "expert_nvfp4_2", "expert_mxfp8_4", "expert_mxfp8_2",
                     "diag_unpack_rowpair_nvfp4_16", "diag_unpack_rowpair_nvfp4_8",
                     "diag_arith_rowpair_nvfp4_16", "diag_arith_rowpair_nvfp4_8",
                     "diag_arith_rowpair_mxfp8_16", "diag_arith_rowpair_mxfp8_8",
                     "diag_unpack_expert_nvfp4_4", "diag_unpack_expert_nvfp4_2"]
        let pipes: [String: MTLComputePipelineState] = Dictionary(uniqueKeysWithValues: names.map { ($0, pipe($0)) })
        let w = Weights(model, device)
        let stride = WSLOTS * WH
        func make(_ floats: Int) -> MTLBuffer { device.makeBuffer(length: floats * 4, options: .storageModeShared)! }
        let xq = make(T * stride), actq = make(T * stride), y13 = make(T * stride), y2 = make(T * stride)
        let y13n = make(T * stride), y2n = make(T * stride)
        // Deterministic non-zero bf16-valued inputs; values do not affect addresses or branches.
        let xp = xq.contents().bindMemory(to: Float.self, capacity: T * stride)
        let ap = actq.contents().bindMemory(to: Float.self, capacity: T * stride)
        for t in 0..<T {
            let b = t * stride
            for i in 0..<WH { xp[b + i] = Float((i & 7) - 3) * 0.25 }
            for i in 0..<(WSLOTS * 1152) { ap[b + i] = Float((i % 7) - 3) * 0.125 }
        }
        memset(y13.contents(), 0, y13.length); memset(y2.contents(), 0, y2.length)
        memset(y13n.contents(), 0, y13n.length); memset(y2n.contents(), 0, y2n.length)
        let dummy = make(8)
        let fp8 = make(256)
        let f8 = fp8.contents().bindMemory(to: Float.self, capacity: 256)
        for b in 0..<256 {
            let e = (b >> 3) & 15, m = Float(b & 7)
            let mag = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
            f8[b] = b & 128 != 0 ? -mag : mag
        }
        func buildClasses(_ v: Int, _ T: Int, _ order: String) -> [[WTile]] {
            var byE = Array(repeating: [UInt32](), count: 128)
            for t in 0..<T {
                let base = (v * TOKENS_MAX + t) * WSLOTS
                for k in 0..<WSLOTS {
                    let e = Int(routes[base + k])
                    if e < 128 { byE[e].append(UInt32(t * WSLOTS + k)) }
                }
            }
            var classes = Array(repeating: [WTile](), count: 4)
            for e in 0..<128 {
                let items = byE[e], u = items.count
                if u == 0 { continue }
                let full = u / 16
                for j in 0..<full {
                    var it = Array(items[(j * 16)..<(j * 16 + 16)])
                    it += Array(repeating: it[15], count: 0)
                    classes[0].append(WTile(expert: UInt32(e), count: 16, item: it))
                }
                let left = u % 16
                if left > 0 {
                    let last = left > 8 ? 0 : left > 4 ? 1 : left > 2 ? 2 : 3
                    var it = Array(items[(full * 16)..<u])
                    while it.count < 16 { it.append(it.last!) }
                    classes[last].append(WTile(expert: UInt32(e), count: UInt32(left), item: it))
                }
            }
            if order == "interleaved" {
                for c in 0..<4 {
                    let grouped = classes[c]
                    if grouped.isEmpty { continue }
                    var groups: [UInt32: [WTile]] = [:]
                    var experts: [UInt32] = []
                    for t in grouped {
                        if groups[t.expert] == nil { experts.append(t.expert) }
                        groups[t.expert, default: []].append(t)
                    }
                    var out: [WTile] = []; var idx = 0
                    while out.count < grouped.count {
                        for e in experts {
                            if idx < groups[e]!.count { out.append(groups[e]![idx]) }
                        }
                        idx += 1
                    }
                    classes[c] = out
                }
            }
            return classes
        }
        func tileBuffer(_ tiles: [WTile]) -> MTLBuffer {
            var words = [UInt32]()
            words.reserveCapacity(tiles.count * 18)
            for t in tiles {
                words.append(t.expert); words.append(t.count); words.append(contentsOf: t.item)
            }
            let b = device.makeBuffer(length: max(4, words.count * 4), options: .storageModeShared)!
            words.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, $0.count) }
            return b
        }
        // Prebuild tile buffers for all 48 visits (same tiles, only order differs).
        var allTiles = [[[WTile]]]() // [visit][class]
        var counts = [Int](repeating: 0, count: 4)
        var validUsers = 0
        for v in 0..<VISITS {
            var cls = buildClasses(v, T, order)
            if arm == "partial" {
                // Deletion bound: wide classes 0 and 1 only; thin classes 2/3 stay.
                let widths = [16, 8, 4, 2]
                for c in 0..<2 { cls[c] = cls[c].filter { Int($0.count) == widths[c] } }
            }
            allTiles.append(cls)
            for c in 0..<4 {
                counts[c] += cls[c].count
                for t in cls[c] { validUsers += Int(t.count) }
            }
        }
        let totalUsers = VISITS * T * WSLOTS
        var allBufs = [[MTLBuffer?]]()
        for v in 0..<VISITS {
            var row = [MTLBuffer?]()
            for c in 0..<4 { row.append(allTiles[v][c].isEmpty ? nil : tileBuffer(allTiles[v][c])) }
            allBufs.append(row)
        }
        func encodeExpert(_ enc: MTLComputeCommandEncoder, _ v: Int, _ nv: Bool, _ wName: String, _ sName: String,
                          _ extra: (String, String)?, _ x: MTLBuffer, _ y: MTLBuffer, cols: Int, perSlot: Bool,
                          _ bufs: [MTLBuffer?]) {
            let layer = visitLayer[v]
            let p = "layers.\(layer).mlp.experts."
            let classes = allTiles[v]
            for c in 0..<4 {
                let tiles = classes[c]
                if tiles.isEmpty { continue }
                let width = [16, 8, 4, 2][c]
                let pair = width >= 8
                var kname = (pair ? "rowpair_" : "expert_") + (nv ? "nvfp4_" : "mxfp8_") + "\(width)"
                if pair && width >= 8 {
                    if arm == "unpack" && nv { kname = "diag_unpack_rowpair_nvfp4_\(width)" }
                    if arm == "arith" { kname = "diag_arith_rowpair_" + (nv ? "nvfp4_" : "mxfp8_") + "\(width)" }
                } else if !pair && arm == "unpack" && nv {
                    kname = "diag_unpack_expert_nvfp4_\(width)"
                }
                if kname == "rowpair_nvfp4_16" { kname = nv16 }
                let ps = pipes[kname]!
                enc.setComputePipelineState(ps)
                enc.setBuffer(w.buffer, offset: w[p + wName], index: 0)
                enc.setBuffer(w.buffer, offset: w[p + sName], index: 1)
                if nv, let ex = extra {
                    enc.setBuffer(w.buffer, offset: w[p + ex.0], index: 2)
                    enc.setBuffer(w.buffer, offset: w[p + ex.1], index: 3)
                } else {
                    enc.setBuffer(dummy, offset: 0, index: 2)
                    enc.setBuffer(dummy, offset: 0, index: 3)
                }
                let tb = bufs[c]!
                enc.setBuffer(tb, offset: 0, index: 4)
                enc.setBuffer(x, offset: 0, index: 5)
                enc.setBuffer(y, offset: 0, index: 6)
                var args = WTileArgs(cols: UInt32(cols), perSlot: perSlot ? 1 : 0, stride: UInt32(stride))
                withUnsafeBytes(of: &args) { enc.setBytes($0.baseAddress!, length: 12, index: 7) }
                enc.setBuffer(fp8, offset: 0, index: 8)
                let grid = MTLSize(width: WH / (pair ? 32 : 8), height: tiles.count, depth: 1)
                let threads = kname == sharedScale ? 128 : (pair ? 256 : 32)
                enc.dispatchThreadgroups(grid, threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
            }
        }
        let cb = queue.makeCommandBuffer()!
        let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
        let enc = cb.makeComputeCommandEncoder(descriptor: pass)!
        for v in 0..<VISITS {
            let nv = visitLayer[v] < 20
            let ex = nv ? ("w13_weight_amax", "w13_weight_outer_scale_denominator") : nil
            let ex2 = nv ? ("w2_weight_amax", "w2_weight_outer_scale_denominator") : nil
            let y13v = v == 0 ? y13n : y13, y2v = v == 0 ? y2n : y2
            encodeExpert(enc, v, nv, "w13_weight", "w13_weight_scale", ex, xq, y13v, cols: WH, perSlot: false, allBufs[v])
            encodeExpert(enc, v, nv, "w2_weight", "w2_weight_scale", ex2, actq, y2v, cols: 1152, perSlot: true, allBufs[v])
            enc.memoryBarrier(scope: .buffers)
        }
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        if let e = cb.error { die("run GPU: \(e)") }
        let gpu = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
        func hex(_ b: MTLBuffer, _ bytes: Int) -> String {
            var h = SHA256()
            h.update(bufferPointer: UnsafeRawBufferPointer(start: b.contents(), count: bytes))
            return h.finalize().map { String(format: "%02x", $0) }.joined()
        }
        let nbytes = T * stride * 4
        let armLabel = arm == "arith" ? "arith_substitution" : arm
        print(String(format: "RESULT T %d order %@ arm %@ gpu_ms %.3f per256_ms %.3f tiles %d,%d,%d,%d valid_users %d/%d hash13_nv4 %@ hash2_nv4 %@ hash13_last %@ hash2_last %@",
                     T, order, armLabel, gpu, gpu * 256.0 / Double(T), counts[0], counts[1], counts[2], counts[3],
                     validUsers, totalUsers, hex(y13n, nbytes), hex(y2n, nbytes), hex(y13, nbytes), hex(y2, nbytes)))
    }
}
