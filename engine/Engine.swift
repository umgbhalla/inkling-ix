// One token through the 48 layer visits: prelude 0-5, core 6-17 three times, coda 18-23.
import Foundation
import Metal
import CryptoKit

let H = 2304, VOCAB = 200058
let HEAD_CAP = 16384
let GLOBAL: Set<Int> = [5, 11, 17, 23]

private struct HeadScreenArgs { var rows: UInt32; var nb: UInt32 }
private struct HeadBatchArgs { var rows: UInt32; var nb: UInt32; var stride: UInt32 }
private struct HeadReduceArgs { var rows: UInt32 }
private struct HeadCompactArgs { var rows: UInt32; var cap: UInt32; var ng: UInt32 }
private struct HeadGatherArgs { var cols: UInt32 }
private struct HeadFallbackArgs { var cols: UInt32; var cap: UInt32 }
private struct HeadPickArgs { var rows: UInt32; var cap: UInt32 }
private struct HeadMatrixArgs { var rows, nb, yStride, tokens: UInt32 }
private struct LaneConvArgs { var cols, packedRows, stride, tokens, pos: UInt32 }
private struct GemmConvArgs { var cols, round, stride, tokens, pos: UInt32 }

// The loop visits the same physical layer with separate KV state on each pass.
private enum VisitPlan {
    static let prelude = 0..<6, core = 6..<18, coda = 18..<24, passes = 0..<3
    static let layers = Array(prelude) + passes.flatMap { _ in core } + Array(coda)
}

/// Byte offsets in each of the key and value buffers.
struct KVLayout {
    static let window = 1024, chunk = 512
    /// Rows of a local visit. A chunk writes its rows before the oldest token of the chunk has read its window.
    static let ring = window + chunk  // RING in kernels/common.h
    static let block = 4096  // positions that global attention adds up at a time (BLOCK_ROWS in kernels/common.h)
    static let past = 32, draft = past - 3  // conv input ring (PAST in kernels/common.h) and the longest step it can undo
    static let rowBytes = 1024 * MemoryLayout<UInt16>.stride
    private(set) var starts: [Int] = []
    private(set) var bytes = 0

    init(cap: Int) {
        for layer in VisitPlan.layers {
            starts.append(bytes)
            let rows = GLOBAL.contains(layer) ? cap : min(cap, Self.ring)
            bytes += rows * Self.rowBytes
        }
    }

    func offset(visit: Int, pos: Int) -> Int {
        let global = GLOBAL.contains(VisitPlan.layers[visit])
        let row = global ? pos : pos % Self.ring
        return starts[visit] + row * Self.rowBytes
    }
}

/// Named f32 regions of one scratch buffer.
struct Arena {
    private(set) var offsets: [String: Int] = [:]
    private(set) var size = 0
    mutating func add(_ name: String, _ floats: Int) {
        offsets[name] = size
        size += (floats * 4 + 255) / 256 * 256
    }
}

final class Engine {
    typealias Ref = (MTLBuffer, Int)
    private static let historyBytes = 48 * 4 * KVLayout.past * H * 4
    private static let tileSpan = 128, tileWords = 18  // SPAN and Tile in kernels/moe.metal
    let device = MTLCreateSystemDefaultDevice()!
    let queue: MTLCommandQueue
    let w: Weights
    private let pairGrid: MTLBuffer
    // NVFP4 uses four SIMD groups. Distinct names keep older libraries
    // from running with the wrong group size.
    private static let pairedThreads = [
        "plan_rowpair": 128,
        "rowpair_nvfp4_8_scale": 128, "rowpair_nvfp4_16_scale": 128,
        "rowpair_mxfp8_8": 256, "rowpair_mxfp8_16": 256,
    ]
    private let pairedRowsAvailable: Bool
    private var usePairedRows: Bool { pairedRowsAvailable && active.count >= 32 }
    let cap: Int  // longest sequence
    let kv: KVLayout
    private(set) var pipes: [String: MTLComputePipelineState] = [:]
    private let layout, laneTable: DenseTable?
    private let firstLayer: FirstLayer?
    private let queries: MTLBuffer
    private let queryOffsets: [String: Int]
    private var arena = Arena()
    let scratch, keys, values, history, fp8Table, token, generated: MTLBuffer
    let headCodes, headScales, headErr: MTLBuffer
    let headLow, headHigh, headPartial, headIds, headCand, headLogits, headHnorm, headCtrl, headFargs: MTLBuffer
    let headAvailable: Bool
    private let headBatch: Int
    private var cb: MTLCommandBuffer!
    private var enc: MTLComputeCommandEncoder!
    fileprivate struct ArgPatch {
        enum Kind { case addPos; case tau(Bool, Int) }
        let offset: Int
        let kind: Kind
    }
    private var argBuffer: MTLBuffer?
    private var argCursor = 0
    private var argPatches: [ArgPatch] = []
    private var pickOutput: MTLBuffer?
    private var pooling = false
    /// Tokens the next dispatches work on, as a range inside the current chunk. Each token owns one copy of the
    /// scratch regions, `arena.size` bytes apart.
    private var active = 0..<1
    /// (L4) Reading a prompt sums attention in the order of the matrix units. Written tokens and checks keep the exact order,
    /// so the text is the same with and without a drafter. IX_EXACT=1 reads in the exact order too.
    private let matrixPrompt = ProcessInfo.processInfo.environment["IX_EXACT"] != "1"
    private var readingMatrix = false
    let chunk: Int  // most tokens per prompt step; may be less than asked for
    /// Set to time every stage. A stage is the work between two barriers; timing gives each its own encoder.
    var profile: Profile?
    /// Gets the features of every token when set.
    var drafter: Drafter?
    /// Called after each visit in trace mode, once the GPU is done: visit, slot of the residual stream.
    var onVisit: ((Int, Int) -> Void)?

    /// Texts held at once. Each lane owns its caches, conv inputs, current token and output log.
    let lanes: Int
    /// The lane of steps that work on one text.
    var lane = 0
    /// Set while a step serves several texts: token t of the step belongs to owners[t].
    typealias Owner = (lane: Int, pos: Int)
    private var owners: [Owner]?

    /// Set to draw tokens instead of taking the best one.
    var sampling: Sampling? { didSet { drafter?.sampling = sampling } }

    init(model: String, library: String, cap: Int, chunk: Int = 1, lanes: Int = 1, sampling: Sampling? = nil) {
        self.lanes = lanes
        self.sampling = sampling
        precondition((1...KVLayout.chunk).contains(chunk))
        self.cap = cap
        queue = device.makeCommandQueue()!
        let weights = Weights(model, device)
        w = weights
        let lib = try! device.makeLibrary(URL: URL(fileURLWithPath: library))
        // Keep the old planner and consumers together if any optional pipeline is absent.
        for name in lib.functionNames {
            if name == "attn_res_pair" || name == "message_pair" || name == "mx_simd" {
                if let fn = lib.makeFunction(name: name),
                   let p = try? device.makeComputePipelineState(function: fn),
                   p.threadExecutionWidth == 32,
                   p.maxTotalThreadsPerThreadgroup >= (name == "mx_simd" ? 128 : 768) {
                    pipes[name] = p
                }
                continue
            }
            if name == "lane_step" || name == "windowed_wo_gated" || name == "route_short" || name == "gemm_step8" {
                if let fn = lib.makeFunction(name: name) {
                    pipes[name] = try? device.makeComputePipelineState(function: fn)
                }
                continue
            }
            if name.hasPrefix("rowpair_") || name == "plan_rowpair" {
                if let threads = Self.pairedThreads[name], let fn = lib.makeFunction(name: name),
                   let p = try? device.makeComputePipelineState(function: fn),
                   p.threadExecutionWidth == 32,
                   p.maxTotalThreadsPerThreadgroup >= threads,
                   p.staticThreadgroupMemoryLength <= device.maxThreadgroupMemoryLength {
                    pipes[name] = p
                }
                continue
            }
            pipes[name] = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!)
        }
        if sampling != nil, let missing = Set(Sampling.kernels).subtracting(lib.functionNames).min() {
            fatalError("sampling needs the kernel \(missing), which this build does not have")
        }
        let regions: [(String, Int)] = [
            ("R", 8 * H),  // residual slots, see step()
            ("s", 3 * H), ("u", H), ("msg", 4 * H), ("mixed", 4 * H), ("xi", 3 * H), ("moe_x", H), ("pair", 8 * H), ("ctl", 4 * 64),
            ("qraw", 3072), ("kraw", 1024), ("vraw", 1024), ("rel", 384), ("gate", 3072), ("sink", 24),
            ("ktap", 32), ("vtap", 32), ("q", 3072), ("bias", 24 * 1024), ("score", 24 * cap), ("attn", 3072),
            ("parts", 24 * 130 * ((cap + KVLayout.block - 1) / KVLayout.block)),
            ("wo", H), ("zeta", 128), ("ids", 8), ("gamma", 8), ("tiles", (3 * Self.tileSpan + (KVLayout.chunk * 8 + 128 * 7) / 16) * Self.tileWords), ("grid", 12), ("xq", H), ("h13", 8 * H), ("act", 8 * 1152),
            ("actq", 8 * 1152), ("rows", 8 * H), ("moe_out", H), ("F", H), ("y", H), ("logits", VOCAB), ("best", 512),
        ]
        for (name, n) in regions { arena.add(name, n) }
        // 512 tokens need 1.366 GB of scratch at cap 11,000 [S]. Keep the
        // working set bounded and fall back to a smaller chunk when memory is short.
        let working = max(64 << 20, Int(device.recommendedMaxWorkingSetSize) / 16)
        let budget = min(2 << 30, min(Int(device.maxBufferLength), working))
        var chosen = Self.fittingChunk(chunk, arena: arena.size, budget: budget)
        let gpu = device
        var scratchBuffer: MTLBuffer?
        while scratchBuffer == nil {
            let rows = chosen == 1 ? 1 : (chosen + 15) / 16 * 16
            if let b = gpu.makeBuffer(length: arena.size * rows, options: .storageModeShared) {
                memset(b.contents(), 0, b.length)
                scratchBuffer = b
            } else if chosen > 1 {
                chosen = chosen <= 16 ? 1 : max(16, (chosen / 2) / 16 * 16)
            } else {
                fatalError("cannot allocate scratch for one token")
            }
        }
        self.chunk = chosen
        scratch = scratchBuffer!
        let chunk = chosen
        func make(_ bytes: Int) -> MTLBuffer {
            let b = gpu.makeBuffer(length: bytes, options: .storageModeShared)!
            memset(b.contents(), 0, bytes)
            return b
        }
        // The matrix form loads whole tiles of eight rows and masks the unused ones.
        kv = KVLayout(cap: matrixPrompt ? (cap + 7) / 8 * 8 : cap)
        keys = make(kv.bytes * lanes)
        values = make(kv.bytes * lanes)
        history = make(Self.historyBytes * lanes)
        token = make(max(16, lanes * 4))
        generated = make(cap * 4 * lanes)
        pairedRowsAvailable = Set(Self.pairedThreads.keys).isSubset(of: pipes.keys)
        pairGrid = make(12 * 4)
        if pipes["windowed"] != nil && pipes["windowed_wo"] != nil {
            layout = DenseTable(library: library, model: model, original: weights, device: device)
        } else {
            layout = nil
        }
        if chunk >= 4, let step = pipes["lane_step"], step.threadExecutionWidth == 32,
           step.maxTotalThreadsPerThreadgroup >= 512 {
            laneTable = DenseTable(library: library, model: model, original: weights, device: device, format: .lanes)
        } else {
            laneTable = nil
        }
        firstLayer = FirstLayer(library: library, model: model, device: device)
        let names = (0..<23).map { "attn_res.attn_queries.\($0)" } + (0..<24).map { "attn_res.mlp_queries.\($0)" }
            + ["attn_res.output_query", "middle_cycle_cross_pass_queries", "middle_cycle_cross_pass_kv_queries"]
        let sizes = names.map { weights.shape($0)!.reduce(1, *) }
        queries = make(sizes.reduce(0, +) * 4)
        var offsets: [String: Int] = [:], next = queries.contents().assumingMemoryBound(to: Float.self)
        for (name, n) in zip(names, sizes) {
            let q = (weights.buffer.contents() + weights[name]).assumingMemoryBound(to: Float.self)
            offsets[name] = UnsafeRawPointer(next) - UnsafeRawPointer(queries.contents())
            for i in 0..<n { next[i] = q[i] / 48 }  // sqrt(H)
            next += n
        }
        queryOffsets = offsets
        fp8Table = make(256 * 4)
        let fp8 = fp8Table.contents().bindMemory(to: Float.self, capacity: 256)
        for b in 0..<256 {
            let e = (b >> 3) & 15, m = Float(b & 7)
            let mag = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
            fp8[b] = b & 128 != 0 ? -mag : mag
        }
        // Certified 5-bit head table built by engine/build_head.py into build/head_table.
        // Missing table -> full-head fallback; present table must match this model's unembed fingerprint.
        func u32le(_ x: Int) -> Data {
            var v = UInt32(x).littleEndian
            return Data(bytes: &v, count: 4)
        }
        func unembedFingerprint() -> String {
            let shape = weights.shape("unembed.weight") ?? [0, 0]
            let rt = shape[0], d = shape[1], total = rt * d * 2
            var h = SHA256()
            h.update(data: u32le(rt)); h.update(data: u32le(d)); h.update(data: u32le(VOCAB))
            h.update(data: Data("BF16".utf8))
            let base = weights.buffer.contents().advanced(by: weights["unembed.weight"])
            for i in 0..<8 {
                let chunk = Data(bytes: base + i * (total / 8), count: 4096)
                h.update(data: chunk)
            }
            h.update(data: Data(bytes: base + (total - 4096), count: 4096))
            return h.finalize().map { String(format: "%02x", $0) }.joined()
        }
        let tableDir = URL(fileURLWithPath: library).deletingLastPathComponent().appendingPathComponent("head_table")
        let metaURL = tableDir.appendingPathComponent("meta.json")
        let fm = FileManager.default
        func refuse(_ msg: String) -> Never {
            FileHandle.standardError.write(("ERROR: " + msg + "\n").data(using: .utf8)!)
            exit(1)
        }
        if fm.fileExists(atPath: metaURL.path) {
            let metaData = try! Data(contentsOf: metaURL)
            guard let headMeta = try? JSONSerialization.jsonObject(with: metaData) as? [String: Any] else {
                refuse("head table meta.json is malformed; rebuild with engine/build_head.py MODEL")
            }
            guard (headMeta["rows"] as? Int) == VOCAB && (headMeta["D"] as? Int) == H && (headMeta["nb"] as? Int) == 72 else {
                refuse("head table shape mismatch; rebuild with engine/build_head.py MODEL")
            }
            let fp = unembedFingerprint()
            guard (headMeta["unembed_fingerprint"] as? String) == fp else {
                refuse("head table fingerprint mismatch (wrong model?); rebuild with engine/build_head.py MODEL")
            }
            func table(_ name: String) -> MTLBuffer {
                let url = tableDir.appendingPathComponent(name)
                guard fm.fileExists(atPath: url.path) else {
                    refuse("head table missing \(name); rebuild with engine/build_head.py MODEL")
                }
                let d = try! Data(contentsOf: url)
                let b = gpu.makeBuffer(length: d.count, options: .storageModeShared)!
                d.withUnsafeBytes { _ = memcpy(b.contents(), $0.baseAddress!, d.count) }
                return b
            }
            headCodes = table("codes.bin")
            headScales = table("scales.bin")
            headErr = table("rowerr.bin")
            headAvailable = true
        } else {
            headCodes = make(1); headScales = make(1); headErr = make(1)
            headAvailable = false
            FileHandle.standardError.write("warning: head table missing; using full head\n".data(using: .utf8)!)
        }
        // Every token of a check has its own slots, so all steps of the head run side by side.
        let batchKernels = [2, 3, 4, 8].allSatisfy { lib.functionNames.contains("head_screen_x\($0)") }
        headBatch = headAvailable && batchKernels ? 8 : 1
        headLow = make(VOCAB * 4 * headBatch)
        headHigh = make(VOCAB * 4 * headBatch)
        headPartial = make(128 * 4 * headBatch)
        headIds = make(VOCAB * 4 * headBatch)
        headCand = make(VOCAB * 4 * headBatch)
        headLogits = make(VOCAB * 4 * headBatch)
        headHnorm = make(4 * headBatch)
        headCtrl = make(20 * headBatch)
        headFargs = make(12 * headBatch)
        let headCtrlP = headCtrl.contents().bindMemory(to: UInt32.self, capacity: 5 * headBatch)
        for i in 0..<headBatch {
            headCtrlP[5 * i + 1] = 1
            headCtrlP[5 * i + 2] = 1
        }
        let headFargsP = headFargs.contents().bindMemory(to: UInt32.self, capacity: 3 * headBatch)
        for i in 0..<headBatch {
            headFargsP[3 * i + 1] = 1
            headFargsP[3 * i + 2] = 1
        }
    }

    /// Largest requested chunk whose padded scratch fits the budget. The GEMM
    /// kernels read and write whole groups of 16 tokens.
    static func fittingChunk(_ requested: Int, arena: Int, budget: Int) -> Int {
        guard requested > 1, arena > 0 else { return 1 }
        let fit = max(1, budget / arena)
        return fit < 16 ? 1 : max(1, min(requested, fit / 16 * 16))
    }

    /// A scratch region, moved on by some floats.
    func at(_ name: String, _ floats: Int = 0) -> Ref { (scratch, arena.offsets[name]! + floats * 4) }
    private func slot(_ i: Int) -> Ref { at("R", i * H) }
    private func weight(_ name: String, _ bytes: Int = 0) -> Ref { (w.buffer, w[name] + bytes) }
    /// A query of the residual mix, divided by sqrt(H) once and for all.
    private func query(_ name: String, _ bytes: Int = 0) -> Ref {
        if ProcessInfo.processInfo.environment["LAB_Q48"] == nil && (form == 0 || labRaw) { return weight(name, bytes) }
        return (queries, queryOffsets[name]! + bytes)
    }
    let labRaw = ProcessInfo.processInfo.environment["LAB_ONLY"].map { !$0.contains("attn_res") } ?? false  // LAB

    // MARK: encoding helpers

    private func argOffset(_ size: Int) -> Int {
        let offset = (argCursor + 255) / 256 * 256
        precondition(offset + max(size, 1) <= (argBuffer?.length ?? 0))
        argCursor = offset + size
        return offset
    }
    /// Position word in an argument struct (placeholder position is 0, so fill adds the real position).
    private static func posPatchOffset(_ kernel: String) -> Int? {
        switch kernel {
        case "kv_store", "query_chunk", "save_history", "attention_chunk", "attention_chunk_compact",
             "attention_team_local", "attention_team_global", "residual", "conv_static": return 0
        case "lane_step_wo_conv", "gemm_step_wo_conv": return 16
        case "draft_keep": return 8
        default: return nil
        }
    }
    private func recordPatch(_ kernel: String, _ offset: Int) {
        if let word = Self.posPatchOffset(kernel) { argPatches.append(ArgPatch(offset: offset + word, kind: .addPos)) }
    }
    private func bindBlob<A>(_ kernel: String, _ a: A, index: Int) {
        let size = MemoryLayout<A>.size
        if pooling {
            let offset = argOffset(size)
            _ = withUnsafeBytes(of: a) { memcpy(argBuffer!.contents().advanced(by: offset), $0.baseAddress!, $0.count) }
            enc.setBuffer(argBuffer!, offset: offset, index: index)
            recordPatch(kernel, offset)
        } else {
            withUnsafeBytes(of: a) { enc.setBytes($0.baseAddress!, length: $0.count, index: index) }
        }
    }
    private func bindArray(_ kernel: String, _ buffers: [Ref], _ args: [UInt32], token t: Int) {
        enc.setComputePipelineState(pipes[kernel]!)
        profile?.add(kernel)
        for (i, b) in buffers.enumerated() { enc.setBuffer(b.0, offset: b.1 + (b.0 === scratch ? t * arena.size : 0), index: i) }
        if pooling {
            let offset = argOffset(args.count * 4)
            _ = args.withUnsafeBytes { memcpy(argBuffer!.contents().advanced(by: offset), $0.baseAddress!, $0.count) }
            enc.setBuffer(argBuffer!, offset: offset, index: buffers.count)
            recordPatch(kernel, offset)
        } else {
            enc.setBytes(args, length: args.count * 4, index: buffers.count)
        }
    }
    private static func tau(_ pos: Int, _ t: Int, _ global: Bool) -> Float {
        global ? 1 + 0.1 * log(max(Float(pos + t + 1) / 8192, 1)) : 0
    }
    private func bindTau(_ values: [Float], index: Int, global: Bool) {
        if pooling {
            let offset = argOffset(values.count * 4)
            _ = values.withUnsafeBytes { memcpy(argBuffer!.contents().advanced(by: offset), $0.baseAddress!, $0.count) }
            enc.setBuffer(argBuffer!, offset: offset, index: index)
            argPatches.append(ArgPatch(offset: offset, kind: .tau(global, values.count)))
        } else {
            values.withUnsafeBytes { enc.setBytes($0.baseAddress!, length: $0.count, index: index) }
        }
    }
    /// Position-free prepared checks exist only for the current short-check kernel choices.
    var supportsPositionFree: Bool {
        profile == nil && onVisit == nil && pipes["query_chunk"] != nil && pipes["attention_chunk"] != nil
    }

    /// Scratch refs move on to token t's copy; weights, caches and head buffers stay.
    private func bind<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, token t: Int) {
        enc.setComputePipelineState(pipes[kernel]!)
        profile?.add(kernel)
        for (i, b) in buffers.enumerated() { enc.setBuffer(b.0, offset: b.1 + (b.0 === scratch ? t * arena.size : 0), index: i) }
        if let a = args { bindBlob(kernel, a, index: buffers.count) }
    }
    /// Each dispatch uses the same kernel, weights and arguments. Only
    /// scratch buffers move between tokens. Offsets are relative to the
    /// start of the buffer, including when the active range starts late.
    private func forEachToken<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, dispatch: () -> Void) {
        guard let first = active.first else { return }
        bind(kernel, buffers, args, token: first)
        dispatch()
        for t in active.dropFirst() {
            for (i, b) in buffers.enumerated() where b.0 === scratch {
                enc.setBufferOffset(b.1 + t * arena.size, index: i)
            }
            dispatch()
        }
    }
    private func groups<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, _ n: Int, by threads: Int) {
        forEachToken(kernel, buffers, args) {
            enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
        }
    }
    private func group<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, _ n: Int, by threads: Int, token t: Int) {
        bind(kernel, buffers, args, token: t)
        enc.dispatchThreadgroups(MTLSize(width: n, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
    private let labWidths = Dictionary(uniqueKeysWithValues: (ProcessInfo.processInfo.environment["LAB_W"] ?? "").split(separator: ",").map { let p = $0.split(separator: "="); return (String(p[0]), Int(p[1])!) })
    private func spread(_ kernel: String) -> Int { form == 1 ? labWidths[kernel] ?? 256 : 256 }  // LAB
    private func each<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, _ n: Int) {
        forEachToken(kernel, buffers, args) {
            enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: min(n, spread(kernel)), height: 1, depth: 1))
        }
    }
    /// Dispatch one grid row per token. With a group width, n counts
    /// full threadgroups. Otherwise it counts individual threads.
    private func acrossTokens(_ kernel: String, _ buffers: [Ref], _ n: Int, by width: Int? = nil) {
        if active.count > 1 {
            let batch = kernel + "_chunk"
            if pipes[batch] != nil {
                bind(batch, buffers, UInt32(arena.size / 4), token: active.lowerBound)
                let grid = MTLSize(width: n, height: active.count, depth: 1)
                let size = MTLSize(width: width ?? min(n, spread(kernel)), height: 1, depth: 1)
                if width != nil { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: size) }
                else { enc.dispatchThreads(grid, threadsPerThreadgroup: size) }
                return
            }
        }
        if let width { groups(kernel, buffers, none, n, by: width) }
        else { each(kernel, buffers, none, n) }
    }
    private func threads<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, _ n: Int, token t: Int) {
        bind(kernel, buffers, args, token: t)
        enc.dispatchThreads(MTLSize(width: n, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: min(n, spread(kernel)), height: 1, depth: 1))
    }
    private func indirect<A>(_ kernel: String, _ buffers: [Ref], _ args: A?, _ grid: Ref, by threads: Int) {
        bind(kernel, buffers, args, token: active.lowerBound)
        enc.dispatchThreadgroups(indirectBuffer: grid.0, indirectBufferOffset: grid.1,
                                 threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
    private let none: UInt32? = nil
    /// Later dispatches wait for earlier ones.
    private func then() {
        if profile == nil { return enc.memoryBarrier(scope: .buffers) }
        enc.endEncoding()
        open()
    }
    private func open() {
        let pass = MTLComputePassDescriptor()
        pass.dispatchType = .concurrent
        profile?.nextStage(pass)
        enc = cb.makeComputeCommandEncoder(descriptor: pass)!
    }

    // Matches Projection in whole.metal. Only a packed gate may apply its sigmoid here.
    private enum Projection: UInt32 { case full = 0, rounded = 1, gate = 2 }

    private func gemv(_ matrix: String, _ x: Ref, _ y: Ref, rows: Int, cols: Int = H, output: Projection = .rounded) {
        profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))
        if active.count == 1 {
            if let layout, let z = layout.matrices[matrix] {
                let data = (layout.compact,z.compact)
                bind("windowed", [data,x,y], (UInt32(cols),output.rawValue,UInt32(z.packed)), token: 0)
                enc.setBuffer(layout.map,offset:z.map,index:4)
                enc.dispatchThreadgroups(MTLSize(width:rows/2,height:1,depth:1),
                    threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
                return
            }
            precondition(output != .gate)
            return groups("gemv", [weight(matrix), x, y], SIMD2<UInt32>(UInt32(cols), output.rawValue), rows / 2, by: 32)
        }
        if active.count <= 8 {
            let args = SIMD4(UInt32(cols), output.rawValue, UInt32(arena.size / 4), UInt32(active.count))
            if active.count >= 4, output == .rounded, let laneTable, let m = laneTable.matrices[matrix],
               m.rows == rows, m.cols == cols {
                let laneArgs = SIMD4(UInt32(cols), UInt32(m.packed), args.z, args.w)
                enc.setBuffer(laneTable.map, offset: m.map, index: 4)
                return group("lane_step", [(laneTable.compact, m.compact), x, y], laneArgs,
                             rows / 16, by: 512, token: active.lowerBound)
            }
            // A controller has only 64 rows. Split them across eight groups with the same dense chains.
            if rows == 64, let small = pipes["gemm_step8"],
               small.threadExecutionWidth == 32, small.maxTotalThreadsPerThreadgroup >= 512 {
                return group("gemm_step8", [weight(matrix), x, y], args, 8, by: 512, token: active.lowerBound)
            }
            // Keep the thin kernel for the sink and smaller threadgroup limits.
            if rows % 16 == 0, let step = pipes["gemm_step"], step.maxTotalThreadsPerThreadgroup >= 512 {
                return group("gemm_step", [weight(matrix), x, y], args, rows / 16, by: 512, token: active.lowerBound)
            }
            return group(active.count <= 4 ? "gemm_thin4" : "gemm_thin8", [weight(matrix), x, y],
                         args, rows / 2, by: 32, token: 0)
        }
        let tile = rows > 128 && rows % 32 == 0 ? 32 : 8  // small matrices need more, smaller groups
        let prompt = "gemm_prompt\(tile)"
        let parallel = (pipes[prompt]?.maxTotalThreadsPerThreadgroup ?? 0) >= 512
        bind(parallel ? prompt : "gemm_\(tile)", [weight(matrix), x, y],
             SIMD4(UInt32(cols), output.rawValue, UInt32(arena.size / 4), UInt32(active.count)), token: 0)
        enc.dispatchThreadgroups(MTLSize(width: rows / tile, height: (active.count + 15) / 16, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: parallel ? 512 : 32, height: 1, depth: 1))
    }
    private func norm(_ x: Ref, _ gain: String, _ y: Ref) {
        acrossTokens("rms_norm", [x, weight(gain), y], 1, by: 256)
    }
    private struct ResArgs {
        var nsrc, nq: UInt32
        var add: Int32
        var src: (UInt32, UInt32, UInt32, UInt32, UInt32, UInt32)
        init(_ sources: [Int], _ plus: Int?, _ queries: Int) {
            let s = (sources + [0, 0, 0, 0, 0, 0]).map(UInt32.init)
            nsrc = UInt32(sources.count)
            nq = UInt32(queries)
            add = Int32(plus ?? -1)
            src = (s[0], s[1], s[2], s[3], s[4], s[5])
        }
    }
    private func attnRes(_ sources: [Int], plus: Int? = nil, _ query: Ref, _ queries: Int, _ out: Ref,
                         pair: Int? = nil) {
        let args = ResArgs(sources, plus, queries)
        guard let pair else {
            return groups("attn_res", [at("R"), query, out], args, 1, by: 768)
        }
        // Controller pairs are [stream, message]. Each producer fills its own half.
        if queries == 2 {
            groups("message_pair", [at("R"), query, out, at("pair", (2 * pair + 1) * H)], args, 1, by: 768)
        } else {
            groups("attn_res_pair", [at("R"), query, out, at("pair")], (args, UInt32(pair)), 1, by: 768)
        }
    }
    /// Queries, keys, values and position scores of attention, before their norms and convs.
    private func project(_ a: String, _ xi: [Ref]) {
        gemv(a + "wq_du.weight", xi[0], at("qraw"), rows: 3072)
        gemv(a + "wk_dv.weight", xi[1], at("kraw"), rows: 1024)
        gemv(a + "wv_dv.weight", xi[2], at("vraw"), rows: 1024)
        gemv(a + "wr_du.weight", xi[0], at("rel"), rows: 384)
    }
    private func attnResNorm(_ sources: [Int], plus: Int? = nil, _ query: Ref, _ gain: String, _ out: Ref) {
        groups("attn_res_norm", [at("R"), query, weight(gain), out], ResArgs(sources, plus, 1), 1, by: 768)
    }

    // MARK: the model

    /// Layer l as visit v. Residual slots: sources are `blocks` then `partial`; the result goes to `next`.
    private func visit(_ l: Int, _ v: Int, pos: Int, blocks: [Int], partial: Int, next: Int, bank: [Int]?,
                       ids: Ref) {
        let L = "layers.\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), boundary = l % 6 == 0
        let p = UInt32(pos), A = 7
        // Short checks already dispatch one residual mix per token with disjoint scratch.
        let fold = bank != nil && owners == nil && active.count <= 8
            && pipes["attn_res_pair"] != nil && pipes["message_pair"] != nil
        // Only local attention shares one stream across its three controllers.
        let foldAttention = fold && !isGlobal
        func hist(_ stream: Int) -> Ref { history(v, stream, lane) }

        // Layer 0 sees nothing but the token itself, so its projections can come from a table.
        let table = v == 0 ? firstLayer : nil

        // attention inputs (L1-L5)
        var xi = [at("xi"), at("xi"), at("xi")]
        if isGlobal || bank != nil { xi = (0..<3).map { at("xi", $0 * H) } }
        var streams = [Ref](repeating: blocks.isEmpty ? slot(partial) : at("s"), count: 3)
        if table != nil {
            // Nothing to prepare: the table holds the projections themselves.
        } else if !blocks.isEmpty && !isGlobal && bank == nil {
            attnResNorm(blocks + [partial], query("attn_res.attn_queries.\(l - 1)"),
                        L + "attn_norm.weight", xi[0])
        } else {
            if !blocks.isEmpty {
                attnRes(blocks + [partial], query("attn_res.attn_queries.\(l - 1)"), isGlobal ? 3 : 1,
                        at("s"), pair: foldAttention ? 0 : nil)
                if isGlobal { streams = (0..<3).map { at("s", $0 * H) } }
            }
            if let bank {  // messages: 0 attn, 1 mlp, 2 k, 3 v
                let row = 2 * (l - 6) * H * 4
                // The main query writes both message halves. Pair 1 survives until the MLP controller.
                attnRes(bank, query("middle_cycle_cross_pass_queries", row), 2, at("msg"), pair: fold ? 0 : nil)
                attnRes(bank, query("middle_cycle_cross_pass_kv_queries", row), 2, at("msg", 2 * H),
                        pair: foldAttention ? 2 : nil)
                then()
                streams = control(L, [("attn", 0), ("k", 2), ("v", 3)], streams, normed: foldAttention)
            }
            then()
            if isGlobal || bank != nil {
                for (i, n) in ["q", "k", "v"].enumerated() {
                    norm(streams[i], L + (isGlobal ? "\(n)_input_norm.weight" : "attn_norm.weight"), xi[i])
                }
            } else {
                norm(streams[0], L + "attn_norm.weight", xi[0])
            }
        }
        if table == nil { then() }
        // Only the packed, single-owner attention_all path can use this schedule.
        // A long global visit joins blocks. A local visit always fits its ring.
        let overlapGate = !readingMatrix && owners == nil && active.count == 1 && (!isGlobal || pos < KVLayout.block)
            && layout != nil && pipes["attention_ungated"] != nil && pipes["apply_gate"] != nil
        // A few tokens at once are checked guesses: their gate waits for the stage of the queries, which reads little memory.
        let lateGate = owners == nil && active.count > 1 && active.count <= 8
        // Traces expose the original gate and attention vectors. Keep both materialized there.
        let gateFold = overlapGate && onVisit == nil
            && layout?.matrices[a + "gate_attn.weight"] != nil
            && layout?.matrices[a + "wo_ud.weight"] != nil
            && pipes["windowed_wo_gated"]?.threadExecutionWidth == 32
            && (pipes["windowed_wo_gated"]?.maxTotalThreadsPerThreadgroup ?? 0) >= 32
        if let table {
            eachToken(ids) { ids, t, rows in
                bind("lookup", [(table.buffer, 0), ids, at("qraw")],
                     SIMD4<UInt32>(UInt32(FirstLayer.cols), UInt32(arena.size / 4), UInt32(FirstLayer.gate.lowerBound),
                                   UInt32(gateFold ? FirstLayer.gate.upperBound : 0)), token: t)
                enc.dispatchThreads(MTLSize(width: FirstLayer.cols, height: rows, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
        } else {
            project(a, xi)
            if !overlapGate && !lateGate { gemv(a + "gate_attn.weight", xi[0], at("gate"), rows: 3072) }
            gemv(a + "attn_sink_proj.weight", xi[0], at("sink"), rows: 24)
        }
        if isGlobal {
            gemv(a + "k_sconv.weight_proj", xi[1], at("ktap"), rows: 32)
            gemv(a + "v_sconv.weight_proj", xi[2], at("vtap"), rows: 32)
        }
        then()

        // attention (L7-L19)
        if let owners {
            attentionTogether(l, v, owners)
        } else if readingMatrix || active.count > 1 {
            attentionChunk(l, v, pos: pos, hist: hist, gateInput: lateGate && table == nil ? xi[0] : nil)
        } else {  // one token: fused kv_store + query + attention, and wo_ud + conv
            attend(l, v, [(lane, pos)], gateInput: overlapGate ? xi[0] : nil, gateSigmoid: gateFold, gateKnown: table != nil)
            if let layout, let z = layout.matrices[a + "wo_ud.weight"] {
                let data = (layout.compact, z.compact)
                let args = (UInt32(z.cols), p, UInt32(z.packed))
                let taps = weight(L + "attn_sconv.weight")
                if gateFold {
                    bind("windowed_wo_gated", [data, at("attn"), at("gate"), hist(2), taps, slot(A)], args, token: 0)
                    enc.setBuffer(layout.map, offset: z.map, index: 7)
                } else {
                    bind("windowed_wo", [data, at("attn"), hist(2), taps, slot(A)], args, token: 0)
                    enc.setBuffer(layout.map, offset: z.map, index: 6)
                }
                enc.dispatchThreadgroups(MTLSize(width:H/2,height:1,depth:1),
                    threadsPerThreadgroup:MTLSize(width:32,height:1,depth:1))
            } else {
                groups("wo_conv", [weight(a + "wo_ud.weight"), at("attn"), hist(2), weight(L + "attn_sconv.weight"),
                                   slot(A)], SIMD2<UInt32>(3072, p), H / 2, by: 32)
            }
            then()
        }

        // MoE input (L20-L22)
        let query = query("attn_res.mlp_queries.\(l)")
        if bank == nil {
            if boundary { attnResNorm(blocks + [partial, A], query, L + "mlp_norm.weight", at("moe_x")) }
            else { attnResNorm(blocks + [partial], plus: A, query, L + "mlp_norm.weight", at("moe_x")) }
            then()
        } else {
            let sources = blocks + (boundary ? [partial, A] : [partial])
            attnRes(sources, plus: boundary ? nil : A, query, 1, at("u"), pair: fold ? 1 : nil)
            then()
            let u = control(L, [("mlp", 1)], [at("u")], normed: fold)[0]
            then()
            norm(u, L + "mlp_norm.weight", at("moe_x"))
            then()
        }

        // router and experts (L23-L26)
        let nv = l < 20, e = L + "mlp.experts."
        gemv(L + "mlp.gate.weight", at("moe_x"), at("zeta"), rows: 128, output: .full)
        quantise(nv, at("moe_x"), at("xq"), rows: 1, cols: H)
        then()
        let n = active.count
        let plan = SIMD2<UInt32>(UInt32(n), UInt32(arena.size / 4))
        if owners == nil, (2...8).contains(n), let router = pipes["route_short"],
           router.threadExecutionWidth == 32, router.maxTotalThreadsPerThreadgroup >= max(128, n * 32) {
            // A single group can route the whole check and publish the existing pair and quad grids.
            group("route_short", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma"), at("tiles"), at("grid")],
                  plan, 1, by: max(128, n * 32), token: 0)
            then()
        } else {
            acrossTokens("route", [at("zeta"), weight(L + "mlp.gate.bias"), at("ids"), at("gamma")], 1, by: 32)
            then()
            if n > 1 {
                let pair = usePairedRows
                var refs = [at("ids"), at("tiles"), at("grid")]
                if pair { refs.append((pairGrid, 0)) }
                group(pair ? "plan_rowpair" : "plan_experts", refs, plan, 1, by: 128, token: 0)
                then()
            }
        }
        expert(nv, e + "w13_weight", at("xq"), at("h13"), cols: H, perSlot: false)
        then()
        acrossTokens("swiglu", [at("h13"), at("gamma"), at("act")], 8 * 1152)
        then()
        quantise(nv, at("act"), at("actq"), rows: 8, cols: 1152)
        then()
        expert(nv, e + "w2_weight", at("actq"), at("rows"), cols: 1152, perSlot: true)
        then()
        if let owners {
            for (t, o) in owners.enumerated() {
                threads("epilogue", [at("rows"), history(v, 3, o.lane), weight(L + "mlp_sconv.weight"), slot(partial), slot(A),
                                     slot(next), at("moe_out"), at("F")], SIMD2<UInt32>(UInt32(o.pos), boundary ? 1 : 0), H, token: t)
            }
            return then()
        }
        if active.count > 1 {
            acrossTokens("sum_experts", [at("rows"), at("moe_out")], H)
            then()
            threads("residual", [at("moe_out"), hist(3), weight(L + "mlp_sconv.weight"), slot(partial), slot(A), slot(next)],
                    SIMD4(p, UInt32(arena.size / 4), UInt32(active.count), boundary ? 1 : 0), active.count * H, token: 0)
            then()
            return saveHistory(at("moe_out"), hist(3), pos)
        }
        each("epilogue", [at("rows"), hist(3), weight(L + "mlp_sconv.weight"), slot(partial), slot(A), slot(next),
                          at("moe_out"), at("F")], SIMD2<UInt32>(p, boundary ? 1 : 0), H)
        then()
    }

    private func history(_ v: Int, _ stream: Int, _ lane: Int) -> Ref {
        (history, lane * Self.historyBytes + (v * 4 + stream) * KVLayout.past * H * 4)
    }

    /// Keys, values, queries and attention for one token of each owner. A long global visit works in blocks, so that
    /// every GPU core takes part, and joins them after a barrier. Up to KVLayout.block positions both ways give the same bits.
    private func attend(_ l: Int, _ v: Int, _ owners: [Owner], gateInput: Ref? = nil, gateSigmoid: Bool = false,
                        gateKnown: Bool = false) {
        let a = "layers.\(l).attn.", isGlobal = GLOBAL.contains(l), tap = isGlobal ? "static_w" : "weight"
        let room = (cap + KVLayout.block - 1) / KVLayout.block
        let parts = [at("parts"), at("parts", 24 * room), at("parts", 48 * room)]  // maximum, sum and values of each block
        func blocks(_ o: Owner) -> Int { isGlobal ? o.pos / KVLayout.block + 1 : 1 }
        // Few rows end sooner with 8 SIMD groups. From 128 on 32 are faster, as long as each group has a core of its own.
        let wideRows = 128, cores = 40
        func team(_ base: String, rows: Int, groups: Int) -> (String, Int) {
            let wide = base + "_wide"
            if rows >= wideRows, groups * owners.count <= cores, let pipe = pipes[wide],
               pipe.threadExecutionWidth == 32, pipe.maxTotalThreadsPerThreadgroup >= 1024 {
                return (wide, 1024)
            }
            return (base, 256)
        }
        for (t, o) in owners.enumerated() {
            let row = kv.starts[v] + o.lane * kv.bytes, n = blocks(o)
            let tau: Float = isGlobal ? 1 + 0.1 * log(max(Float(o.pos + 1) / 8192, 1)) : 0
            let refs = [at("kraw"), at("vraw"), history(v, 0, o.lane), history(v, 1, o.lane), weight(a + "k_sconv." + tap),
                        weight(a + "v_sconv." + tap), at("ktap"), at("vtap"), (keys, row), (values, row),
                        at("qraw"), at("rel"), weight(a + "q_l2_clip.scale"),
                        weight(a + "rel_l2_clip.scale"), weight(a + "rel_logits_proj.proj"),
                        // The ungated specialization ignores this binding. Keep the gate output unbound.
                        at("sink"), gateInput ?? at("gate"), at("attn"), at("q"), at("score")]
            if n > 1 {
                let (kernel, threads) = team("attention_blocks", rows: o.pos + 1, groups: 8 * n)
                group(kernel, refs + parts, (UInt32(o.pos), UInt32(cap), UInt32(n), tau), 8 * n, by: threads, token: t)
            } else {
                let first = isGlobal ? 0 : max(0, o.pos + 1 - KVLayout.window)
                let base = gateInput == nil ? "attention_all" : "attention_ungated"
                let (kernel, threads) = team(base, rows: o.pos + 1 - first, groups: 24)
                group(kernel, refs, (UInt32(o.pos), UInt32(first), UInt32(cap), isGlobal ? UInt32(1) : UInt32(0), tau),
                      24, by: threads, token: t)
            }
        }
        if let gateInput {
            precondition(owners.count == 1 && blocks(owners[0]) == 1 && active.count == 1)
            if !gateKnown { gemv(a + "gate_attn.weight", gateInput, at("gate"), rows: 3072, output: gateSigmoid ? .gate : .rounded) }
            then()
            if gateSigmoid { return }
            groups("apply_gate", [at("attn"), at("gate")], none, 24, by: 32)
            return then()
        }
        then()
        guard owners.contains(where: { blocks($0) > 1 }) else { return }
        for (t, o) in owners.enumerated() where blocks(o) > 1 {
            group("attention_join", parts + [at("sink"), at("gate"), at("attn")], UInt32(blocks(o)), 24, by: 32, token: t)
        }
        then()
    }

    /// (L7-L19) for one token each of several texts. Every text attends to its own caches at its own position;
    /// the output projection is shared.
    private func attentionTogether(_ l: Int, _ v: Int, _ owners: [Owner]) {
        let L = "layers.\(l).", a = L + "attn.", span = UInt32(arena.size / 4)
        attend(l, v, owners)
        gemv(a + "wo_ud.weight", at("attn"), at("wo"), rows: H, cols: 3072)
        then()
        for (t, o) in owners.enumerated() {
            threads("conv_static", [at("wo"), history(v, 2, o.lane), weight(L + "attn_sconv.weight"), slot(7)],
                    (UInt32(o.pos), span, UInt32(1)), H, token: t)
        }
        then()
        for (t, o) in owners.enumerated() {
            threads("save_history", [at("wo"), history(v, 2, o.lane)], SIMD4(UInt32(o.pos), span, 1, UInt32(H)), H, token: t)
        }
    }

    /// The query kernel still has one group per query head. Only the
    /// attention kernel shares a group across the heads that read one KV row.
    func attentionGrid(_ tokens: Int, _ isGlobal: Bool) -> (kernel: String, groups: Int, threads: Int) {
        if tokens >= 128 && pipes["attention_chunk_compact"] != nil {
            return ("attention_chunk_compact", 8 * tokens, 256)
        }
        // Short checks share one KV head across three queries. Only scoring needs the wider team.
        let team = "attention_team_" + (isGlobal ? "global" : "local")
        if tokens <= 8, let pipe = pipes[team], pipe.threadExecutionWidth == 32, pipe.maxTotalThreadsPerThreadgroup >= 768 {
            return (team, 8 * tokens, 768)
        }
        return ("attention_chunk", 24 * tokens, 256)
    }

    /// (L7-L19) for a chunk: all keys and values first, then every token attends to the cache.
    private func attentionChunk(_ l: Int, _ v: Int, pos: Int, hist: (Int) -> Ref, gateInput: Ref? = nil) {
        let L = "layers.\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), global = UInt32(isGlobal ? 1 : 0)
        let tap = isGlobal ? "static_w" : "weight", row = kv.starts[v] + lane * kv.bytes, n = active.count, span = UInt32(arena.size / 4)
        group("kv_store", [at("kraw"), at("vraw"), hist(0), hist(1), weight(a + "k_sconv." + tap),
                           weight(a + "v_sconv." + tap), at("ktap"), at("vtap"), (keys, row), (values, row)],
              (UInt32(pos), global, span), 8 * n, by: 128, token: 0)
        let queryRefs = [at("qraw"), at("rel"), weight(a + "q_l2_clip.scale"), weight(a + "rel_l2_clip.scale"),
                         weight(a + "rel_logits_proj.proj"), at("q"), at("bias")]
        func tau(_ t: Int) -> Float { Engine.tau(pos, t, isGlobal) }
        if let query = pipes["query_chunk"] {
            bind("query_chunk", queryRefs, SIMD2(UInt32(pos), span), token: 0)
            bindTau(active.map(tau), index: 8, global: isGlobal)
            enc.dispatchThreadgroups(MTLSize(width: 24 * n, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(512, query.maxTotalThreadsPerThreadgroup), height: 1, depth: 1))
        } else {
            for t in active { group("query", queryRefs, (tau(t), UInt32(pos + t)), 24, by: 128, token: t) }
        }
        if let gateInput { gemv(a + "gate_attn.weight", gateInput, at("gate"), rows: 3072) }
        then()
        saveHistory(at("kraw"), hist(0), pos, width: 1024)
        saveHistory(at("vraw"), hist(1), pos, width: 1024)
        let attnRefs = [at("q"), (keys, row), (values, row), at("bias"), at("sink"), at("gate"), at("score"), at("attn")]
        let window = UInt32(isGlobal ? 0 : KVLayout.window)
        if readingMatrix {
            let args = (UInt32(pos), span, UInt32(cap), window, UInt32(n))
            group("attention_matrix", attnRefs, args, 8 * ((3 * n + 7) / 8), by: 256, token: 0)
        } else if pipes["attention_chunk"] != nil {
            let grid = attentionGrid(n, isGlobal)
            group(grid.kernel, attnRefs, SIMD4(UInt32(pos), span, UInt32(cap), window), grid.groups, by: grid.threads, token: 0)
        } else {
            for t in active {
                let first = isGlobal ? 0 : max(0, pos + t + 1 - KVLayout.window)
                group("attention", attnRefs, (UInt32(pos + t), UInt32(first), UInt32(cap), global), 24, by: 256, token: t)
            }
        }
        then()
        let fuse = onVisit == nil && n >= 2 && n <= 8
        if fuse, n >= 4, let laneTable, let m = laneTable.matrices[a + "wo_ud.weight"],
           m.rows == H, m.cols == 3072, let lp = pipes["lane_step_wo_conv"],
           lp.threadExecutionWidth == 32, lp.maxTotalThreadsPerThreadgroup >= 512 {
            let args = LaneConvArgs(cols: 3072, packedRows: UInt32(m.packed),
                                    stride: span, tokens: UInt32(n), pos: UInt32(pos))
            bind("lane_step_wo_conv", [(laneTable.compact, m.compact), at("attn"), slot(7)],
                 args, token: active.lowerBound)
            enc.setBuffer(laneTable.map, offset: m.map, index: 4)
            let h = hist(2); enc.setBuffer(h.0, offset: h.1, index: 5)
            let w = weight(L + "attn_sconv.weight"); enc.setBuffer(w.0, offset: w.1, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: H / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            return then()
        }
        if fuse, H % 16 == 0, let step = pipes["gemm_step"],
           step.maxTotalThreadsPerThreadgroup >= 512,
           let gp = pipes["gemm_step_wo_conv"], gp.threadExecutionWidth == 32,
           gp.maxTotalThreadsPerThreadgroup >= 512 {
            let args = GemmConvArgs(cols: 3072, round: 1, stride: span,
                                    tokens: UInt32(n), pos: UInt32(pos))
            bind("gemm_step_wo_conv", [weight(a + "wo_ud.weight"), at("attn"), slot(7)],
                 args, token: active.lowerBound)
            let h = hist(2); enc.setBuffer(h.0, offset: h.1, index: 4)
            let w = weight(L + "attn_sconv.weight"); enc.setBuffer(w.0, offset: w.1, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: H / 16, height: 1, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
            return then()
        }
        gemv(a + "wo_ud.weight", at("attn"), at("wo"), rows: H, cols: 3072)
        then()
        threads("conv_static", [at("wo"), hist(2), weight(L + "attn_sconv.weight"), slot(7)],
                (UInt32(pos), span, UInt32(n)), n * H, token: 0)
        then()
        saveHistory(at("wo"), hist(2), pos)
    }
    /// Must run after a barrier behind the last reader of this ring.
    private func saveHistory(_ x: Ref, _ ring: Ref, _ pos: Int, width: Int = H) {
        threads("save_history", [x, ring], SIMD4(UInt32(pos), UInt32(arena.size / 4), UInt32(active.count), UInt32(width)),
                (active.count <= KVLayout.draft ? active.count : 4) * width, token: 0)
    }

    /// (L4) Mix cross-pass messages into streams.
    private func control(_ L: String, _ which: [(name: String, message: Int)], _ streams: [Ref], normed: Bool) -> [Ref] {
        let out = which.map { at("mixed", $0.message * H) }
        if !normed {
            for (i, c) in which.enumerated() {
                acrossTokens("pair_norm", [streams[i], at("msg", c.message * H), at("pair", c.message * 2 * H)], 1, by: 256)
            }
            then()
        }
        for c in which {
            gemv(L + "controllers.\(c.name).down_weight", at("pair", c.message * 2 * H), at("ctl", c.message * 64),
                 rows: 64, cols: 2 * H)
        }
        then()
        for (i, c) in which.enumerated() {
            each("controller_up", [streams[i], at("msg", c.message * H), at("ctl", c.message * 64),
                                   weight(L + "controllers.\(c.name).gain_weight"),
                                   weight(L + "controllers.\(c.name).forget_weight"), out[i]], none, H)
        }
        return out
    }
    private func quantise(_ nv: Bool, _ x: Ref, _ y: Ref, rows: Int, cols: Int) {
        if nv {
            acrossTokens("quant_nvfp4", [x, y], rows, by: cols / 16)
        } else if owners == nil && active.count <= 8 && pipes["mx_simd"] != nil {
            bind("mx_simd", [x, y], UInt32(arena.size / 4), token: active.lowerBound)
            enc.dispatchThreadgroups(MTLSize(width: rows * cols / 128, height: active.count, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        } else {
            acrossTokens("quant_mxfp8", [x, y], rows * cols / 32)
        }
    }
    private func expert(_ nv: Bool, _ name: String, _ x: Ref, _ y: Ref, cols: Int, perSlot: Bool) {
        let extra = nv ? [weight(name + "_amax"), weight(name + "_outer_scale_denominator")] : [at("ids"), at("ids")]
        enc.setBuffer(fp8Table, offset: 0, index: 8)
        if active.count > 1 {
            // Top-k selects each expert at most once per token. The planner
            // uses the narrowest tile that fits, so wider grids are empty.
            for (i, width) in [16, 8, 4, 2].enumerated() where active.count > width / 2 {
                let pair = usePairedRows && width >= 8
                let prefix = pair ? "rowpair_" : "expert_"
                let kernel = prefix + "\(nv ? "nvfp4" : "mxfp8")_\(width)" + (pair && nv ? "_scale" : "")
                let threads = pair ? Self.pairedThreads[kernel]! : 32
                let grid = pair ? (pairGrid, i * 12) : at("grid", i * 3)
                indirect(kernel,
                         [weight(name), weight(name + "_scale")] + extra + [at("tiles", (i + 3) % 4 * Self.tileSpan * Self.tileWords), x, y],
                         (UInt32(cols), UInt32(perSlot ? 1 : 0), UInt32(arena.size / 4)), grid, by: threads)
            }
            return
        }
        groups(nv ? "expert_nvfp4" : "expert_mxfp8",
               [weight(name), weight(name + "_scale")] + extra + [at("ids"), x, y],
               SIMD2<UInt32>(UInt32(cols), perSlot ? 1 : 0), 8 * H / 4, by: 32)
    }

    private static func screenWidth(_ count: Int) -> Int { count >= 8 ? 8 : min(count, 4) }

    private static let headParts = (VOCAB + 1023) / 1024

    // Score full verification steps with the same dense chains as the
    // single-token output. The last ten vocabulary rows form no full tile.
    private func fullHeads(after pos: Int) {
        if active.count > 1 {
            let rows = VOCAB / 16 * 16
            gemv("unembed.weight", at("y"), at("logits"), rows: rows, output: .full)
            groups("gemv", [weight("unembed.weight", rows * H * 2), at("y"), at("logits", rows)],
                   SIMD2<UInt32>(UInt32(H), 0), (VOCAB - rows) / 2, by: 32)
        } else {
            gemv("unembed.weight", at("y"), at("logits"), rows: VOCAB, output: .full)
        }
        then()
        for t in active {
            group(noisy("argmax_part", at: 3, after: pos + t), [at("logits"), at("best")], UInt32(VOCAB), Self.headParts, by: 32, token: t)
        }
        then()
    }

    /// The kernel for a pick after the token at position pos, with temperature and noise if they are set.
    private func noisy(_ kernel: String, at index: Int, after pos: Int) -> String {
        guard let sampling else { return kernel }
        let args = Sampling.Args(pos: UInt32(pos + 1), seed: sampling.seed, invT: sampling.invT)
        if pooling {
            let offset = argOffset(MemoryLayout<Sampling.Args>.size)
            _ = withUnsafeBytes(of: args) { memcpy(argBuffer!.contents().advanced(by: offset), $0.baseAddress!, $0.count) }
            enc.setBuffer(argBuffer!, offset: offset, index: index)
            argPatches.append(ArgPatch(offset: offset, kind: .addPos))
        } else {
            var a = args
            enc.setBytes(&a, length: MemoryLayout<Sampling.Args>.size, index: index)
        }
        return kernel + "_final"
    }

    private func screenHeads(after pos: Int) {
        for (i, t) in active.enumerated() {
            group("head_hnorm", [at("y"), (headHnorm, i * 4), (headCtrl, i * 20)], none, 1, by: 256, token: t)
        }
        then()
        let buffers = [(headCodes, 0), (headScales, 0), (headErr, 0), at("y"),
                       (headHnorm, 0), (headLow, 0), (headHigh, 0)]
        if active.count == 1 {
            groups(noisy("head_screen5f", at: 8, after: pos + active.lowerBound), buffers, HeadScreenArgs(rows: UInt32(VOCAB), nb: 72), VOCAB, by: 32)
        } else {
            let args = HeadBatchArgs(rows: UInt32(VOCAB), nb: 72, stride: UInt32(arena.size / 4))
            group(noisy("head_screen_x\(active.count)", at: 8, after: pos + active.lowerBound), buffers, args, VOCAB, by: 32, token: active.lowerBound)
        }
        then()
    }

    /// The picks of a greedy check of 4 to 8 tokens. The matrix units screen all tokens together,
    /// then every token that can still win gets its exact score. The full head runs only after a nonfinite value or norm.
    private func matrixHeads(after pos: Int) {
        let batch = active, n = batch.count, span = UInt32(arena.size / 4)
        for (j, t) in batch.enumerated() {
            group("head_hnorm", [at("y"), (headHnorm, j * 4), (headCtrl, j * 20)], none, 1, by: 256, token: t)
        }
        then()
        bind("head_screen_matrix", [(headCodes, 0), (headScales, 0), (headErr, 0), at("y"),
                                    (headHnorm, 0), (headLow, 0), (headHigh, 0)],
             HeadMatrixArgs(rows: UInt32(VOCAB), nb: 72, yStride: span, tokens: UInt32(n)),
             token: batch.lowerBound)
        enc.dispatchThreadgroups(MTLSize(width: (VOCAB + 127) / 128, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
        then()
        for j in 0..<n {
            group("head_reduce_max", [(headLow, j * VOCAB * 4), (headPartial, j * 128 * 4),
                                      (headCtrl, j * 20), (headFargs, j * 12)],
                  HeadReduceArgs(rows: UInt32(VOCAB)), 128, by: 256, token: 0)
        }
        then()
        for j in 0..<n {
            group("head_compact", [(headHigh, j * VOCAB * 4), (headPartial, j * 128 * 4),
                                   (headIds, j * VOCAB * 4), (headCtrl, j * 20),
                                   (headLow, j * VOCAB * 4), (headFargs, j * 12)],
                  HeadCompactArgs(rows: UInt32(VOCAB), cap: UInt32(VOCAB), ng: 128), 128, by: 256, token: 0)
        }
        then()
        for (j, t) in batch.enumerated() {
            bind("head_gather", [weight("unembed.weight"), at("y"),
                                 (headIds, j * VOCAB * 4), (headCtrl, j * 20),
                                 (headCand, j * VOCAB * 4)],
                 HeadGatherArgs(cols: UInt32(H)), token: t)
            enc.dispatchThreadgroups(indirectBuffer: headCtrl, indirectBufferOffset: j * 20,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        for (j, t) in batch.enumerated() {
            bind("head_full_fallback", [weight("unembed.weight"), at("y"),
                                        (headLogits, j * VOCAB * 4), (headCtrl, j * 20)],
                 HeadFallbackArgs(cols: UInt32(H), cap: UInt32(VOCAB)), token: t)
            enc.dispatchThreadgroups(indirectBuffer: headFargs, indirectBufferOffset: j * 12,
                                     threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        then()
        for (j, t) in batch.enumerated() {
            let log = pos + t
            let tok: Ref = j == n - 1 ? (token, lane * 4) : (headHnorm, j * 4)
            group("head_pick", [(headCand, j * VOCAB * 4), (headIds, j * VOCAB * 4),
                                (headLogits, j * VOCAB * 4), (headCtrl, j * 20),
                                tok, (pooling ? pickOutput! : generated, log * 4)],
                  HeadPickArgs(rows: UInt32(VOCAB), cap: UInt32(VOCAB)), 1, by: 256, token: 0)
        }
    }

    /// Encode a chunk of prompt tokens starting at position pos.
    /// Each encoded command retains its own input until completion. A cached
    /// step can outlive any number of intervening copy or prompt steps.
    private func encodePrompt(pos: Int, input: MTLBuffer, count: Int, heads: Int) -> MTLCommandBuffer {
        active = 0..<count
        defer { active = 0..<1 }
        return encode(pos: pos, ids: (input, 0), heads: heads)
    }

    /// The greedy token after each of the last `heads` tokens lands in generated, the final one also in `token`.
    func step(pos: Int, prompt ids: ArraySlice<Int>, heads: Int, reading: Bool = false) -> MTLCommandBuffer {
        precondition((1...chunk).contains(ids.count))
        readingMatrix = matrixPrompt && reading
        defer { readingMatrix = false }
        let input = device.makeBuffer(bytes: ids.map(UInt32.init), length: ids.count * 4, options: .storageModeShared)!
        return encodePrompt(pos: pos, input: input, count: ids.count, heads: heads)
    }

    struct PreparedStep {
        fileprivate let input: MTLBuffer
        fileprivate let command: MTLCommandBuffer
        fileprivate let count: Int
        fileprivate let args: MTLBuffer?
        fileprivate let picks: MTLBuffer?
        fileprivate let patches: [ArgPatch]

        fileprivate init(input: MTLBuffer, command: MTLCommandBuffer, count: Int,
             args: MTLBuffer? = nil, picks: MTLBuffer? = nil, patches: [ArgPatch] = []) {
            (self.input, self.command, self.count, self.args, self.picks, self.patches) =
                (input, command, count, args, picks, patches)
        }

        /// Fill exactly the inputs encoded for this verification, before submission.
        func fill(_ ids: [Int]) -> MTLCommandBuffer {
            precondition(args == nil && ids.count == count && command.status == .notEnqueued)
            let p = input.contents().bindMemory(to: UInt32.self, capacity: count)
            for (t, id) in ids.enumerated() { p[t] = UInt32(id) }
            return command
        }
        /// Fill a position-free step at its real position and input ids, before submission.
        func fill(at pos: Int, _ ids: [Int]) -> MTLCommandBuffer {
            precondition(ids.count == count && command.status == .notEnqueued)
            let p = input.contents().bindMemory(to: UInt32.self, capacity: count)
            for (t, id) in ids.enumerated() { p[t] = UInt32(id) }
            guard let args else { return command }
            let base = args.contents()
            for patch in patches {
                switch patch.kind {
                case .addPos:
                    let q = base.advanced(by: patch.offset).assumingMemoryBound(to: UInt32.self)
                    q.pointee = q.pointee &+ UInt32(pos)
                case .tau(let global, let n):
                    let q = base.advanced(by: patch.offset).assumingMemoryBound(to: Float.self)
                    for t in 0..<n { q[t] = Engine.tau(pos, t, global) }
                }
            }
            return command
        }
        /// Copy per-step picks into generated after the command completes.
        func copyPicks(to buffer: MTLBuffer, at pos: Int) {
            guard let picks else { return }
            memcpy(buffer.contents().advanced(by: pos * 4), picks.contents(), count * 4)
        }
    }

    /// Reserve input storage without writing placeholder IDs. Tracing commits
    /// during encoding, so only immediate steps may use the visit callback.
    func prepare(pos: Int, count: Int) -> PreparedStep {
        precondition((1...chunk).contains(count) && onVisit == nil)
        let input = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        let command = encodePrompt(pos: pos, input: input, count: count, heads: count)
        return PreparedStep(input: input, command: command, count: count)
    }

    /// Reserve a 2..8 token check whose position and inputs are filled before commit.
    /// All position arguments live in a per-step buffer; output picks go to a per-step buffer.
    func prepareAnyPosition(count: Int) -> PreparedStep? {
        guard supportsPositionFree, (2...8).contains(count), count <= chunk else { return nil }
        let input = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        let args = device.makeBuffer(length: 1 << 20, options: .storageModeShared)!
        let picks = device.makeBuffer(length: count * 4, options: .storageModeShared)!
        pooling = true
        argBuffer = args
        argCursor = 0
        argPatches = []
        pickOutput = picks
        defer {
            pooling = false
            argBuffer = nil
            argCursor = 0
            argPatches = []
            pickOutput = nil
        }
        let command = encodePrompt(pos: 0, input: input, count: count, heads: count)
        return PreparedStep(input: input, command: command, count: count,
                            args: args, picks: picks, patches: argPatches)
    }

    private func drafterKeep(_ drafter: Drafter, _ x: Ref, part: Int, pos: Int) {
        let stride = arena.size / 4, count = active.count
        guard pooling else {
            drafter.keep(enc, x, stride: stride, part: part, pos: pos, count: count)
            return
        }
        drafter.keep(enc, x, stride: stride, part: part, pos: pos, count: count) { kernel, buffers, args, n, rows in
            self.bindArray(kernel, buffers, args, token: 0)
            self.enc.dispatchThreads(MTLSize(width: n, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: min(n, 256), height: 1, depth: 1))
        }
    }

    /// What layer 0 projects from each of these token ids, for the table.
    func firstLayerRows(_ ids: Range<Int>) -> [UnsafeBufferPointer<Float>] {
        precondition(ids.count <= chunk)
        let input = ids.map(UInt32.init), a = "layers.0.attn."
        let list = device.makeBuffer(bytes: input, length: input.count * 4, options: .storageModeShared)!
        active = 0..<ids.count
        defer { active = 0..<1 }
        cb = queue.makeCommandBuffer()!
        open()
        embedNorm((list, 0))
        then()
        norm(slot(0), "layers.0.attn_norm.weight", at("xi"))
        then()
        project(a, [at("xi"), at("xi"), at("xi")])
        gemv(a + "gate_attn.weight", at("xi"), at("gate"), rows: 3072)
        gemv(a + "attn_sink_proj.weight", at("xi"), at("sink"), rows: 24)
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { fatalError("GPU error: \(e)") }
        // The regions follow each other without a gap, so one row is one copy.
        var next = arena.offsets["qraw"]!
        for (name, n) in [("qraw", 3072), ("kraw", 1024), ("vraw", 1024), ("rel", 384), ("gate", 3072), ("sink", 24)] {
            precondition(arena.offsets[name] == next)
            next += n * 4
        }
        let base = scratch.contents() + arena.offsets["qraw"]!
        return (0..<ids.count).map {
            UnsafeBufferPointer(start: (base + $0 * arena.size).assumingMemoryBound(to: Float.self), count: FirstLayer.cols)
        }
    }

    /// Encode one token at position pos, whose id is in `token`.
    func step(pos: Int, head: Bool) -> MTLCommandBuffer { encode(pos: pos, ids: (token, lane * 4), heads: head ? 1 : 0) }

    /// One token for each of several texts, read from and written back to their lanes.
    func step(together texts: [Owner]) -> MTLCommandBuffer {
        precondition((1...min(chunk, 8)).contains(texts.count) && Set(texts.map(\.lane)).count == texts.count)
        precondition(sampling == nil)  // the texts are at different positions
        precondition(texts.allSatisfy { (0..<lanes).contains($0.lane) && (0..<cap).contains($0.pos) } && drafter == nil)
        owners = texts
        active = 0..<texts.count
        defer { owners = nil; active = 0..<1 }
        return encode(pos: 0, ids: (token, 0), heads: texts.count)
    }

    /// Forget the text of a lane. Caches need no clearing: a token never reads a row its own text has not written.
    func clear(lane: Int) -> MTLCommandBuffer {
        let cb = queue.makeCommandBuffer()!, blit = cb.makeBlitCommandEncoder()!
        blit.fill(buffer: history, range: lane * Self.historyBytes..<(lane + 1) * Self.historyBytes, value: 0)
        blit.endEncoding()
        return cb
    }

    /// The ids of a step lie side by side, but texts written together keep theirs by lane.
    private func eachToken(_ ids: Ref, _ dispatch: (_ ids: Ref, _ token: Int, _ rows: Int) -> Void) {
        guard let owners else { return dispatch(ids, active.lowerBound, active.count) }
        for t in active { dispatch((ids.0, ids.1 + owners[t].lane * 4), t, 1) }
    }

    private func embedNorm(_ ids: Ref) {
        eachToken(ids) { ids, t, rows in
            bind("embed_norm", [weight("embed.weight"), ids, weight("embed_norm.weight"), slot(0)], UInt32(arena.size / 4), token: t)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: rows, depth: 1),
                                     threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
    }

    private func encode(pos: Int, ids: Ref, heads: Int) -> MTLCommandBuffer {
        cb = queue.makeCommandBuffer()!
        open()
        embedNorm(ids)

        // Slots: 0 embedding, 1 prelude, (2,3) or (5,6) the two core blocks of a pass, 4 coda, 7 attention output.
        // A pass reads the previous pass's pair as its bank, so passes alternate pairs.
        var v = 0, blocks: [Int] = [], partial = 0
        func run(_ l: Int, next: Int, bank: [Int]?) {
            let target = l % 6 == 0 ? next : partial
            visit(l, v, pos: pos, blocks: blocks, partial: partial, next: target, bank: bank, ids: ids)
            if v == 0, let drafter, let part = drafter.taps[-1] { drafterKeep(drafter, slot(0), part: part, pos: pos) }
            if l % 6 == 0 { blocks.append(partial) }
            partial = target
            if let drafter, let part = drafter.taps[v] {
                then()
                drafterKeep(drafter, slot(partial), part: part, pos: pos)
            }
            if let onVisit {
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                onVisit(v, partial)
                cb = queue.makeCommandBuffer()!
                open()
            }
            v += 1
        }
        for l in VisitPlan.prelude { run(l, next: 1, bank: nil) }
        for pass in VisitPlan.passes {
            let pair = pass % 2 == 0 ? [2, 3] : [5, 6], old = pass % 2 == 0 ? [5, 6] : [2, 3]
            blocks = [0]
            partial = 1
            for l in VisitPlan.core { run(l, next: pair[l / 12], bank: pass == 0 ? nil : old) }
        }
        for l in VisitPlan.coda { run(l, next: 4, bank: nil) }

        if let drafter {
            then()
            attnResNorm(blocks + [partial], query("attn_res.output_query"), "norm.weight", at("y"))
            then()
            drafterKeep(drafter, at("y"), part: drafter.shape.parts - 1, pos: pos)
            // Several heads mean guesses are being checked, so not all of these tokens are final.
            let end = pos + active.count
            if heads <= 1 && end - drafter.ready >= 128 {
                then()
                drafter.read(enc, to: end)
            }
        }

        // (O1, O2) Screen consecutive heads together. Finish each pick
        // before reusing the shared shortlist or updating the token again.
        let first = pos, count = active.count
        // A dense step reads eight inputs even for a short last tile.
        // Start at zero only for full verification. The scratch arena
        // pads that range to a multiple of sixteen tokens.
        let tiled = heads == count && count > 1 && (pipes["gemm_step"]?.maxTotalThreadsPerThreadgroup ?? 0) >= 512
        var batch = 0..<0, screen = headAvailable
        for t in count - heads..<count {
            let home = owners?[t].lane ?? lane, log = home * cap + (owners?[t].pos ?? first + t)
            if t > count - heads { then() }
            if !batch.contains(t) {
                let n = min(8, count - t)
                let matrix = tiled && n >= (headAvailable ? 4 : 2)
                screen = headAvailable && !matrix
                batch = t..<(t + (matrix ? n : Self.screenWidth(min(n, headBatch))))
                active = batch
                // The drafter already computed y for the entire chunk.
                if drafter == nil {
                    attnResNorm(blocks + [partial], query("attn_res.output_query"), "norm.weight", at("y"))
                    then()
                }
                if tiled, (4...8).contains(count), headBatch == 8, sampling == nil, owners == nil,
                   let screen = pipes["head_screen_matrix"], screen.threadExecutionWidth == 32, screen.maxTotalThreadsPerThreadgroup >= 512 {
                    matrixHeads(after: pos)
                    break
                }
                if screen { screenHeads(after: pos) } else { fullHeads(after: pos) }
            }
            active = t..<t + 1
            if screen {
                let i = t - batch.lowerBound
                let low = (headLow, i * VOCAB * 4), high = (headHigh, i * VOCAB * 4)
                let ctrl = (headCtrl, i * 20)
                groups("head_reduce_max", [low, (headPartial, 0), ctrl, (headFargs, 0)],
                       HeadReduceArgs(rows: UInt32(VOCAB)), 128, by: 256)
                then()
                groups("head_compact", [high, (headPartial, 0), (headIds, 0), ctrl,
                                        low, (headFargs, 0)],
                       HeadCompactArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP), ng: 128), 128, by: 256)
                then()
                indirect(noisy("head_gather", at: 6, after: pos + t), [weight("unembed.weight"), at("y"), (headIds, 0), ctrl,
                                         (headCand, 0)], HeadGatherArgs(cols: UInt32(H)), ctrl, by: 32)
                then()
                indirect(noisy("head_full_fallback", at: 5, after: pos + t), [weight("unembed.weight"), at("y"), (headLogits, 0), ctrl],
                         HeadFallbackArgs(cols: UInt32(H), cap: UInt32(HEAD_CAP)), (headFargs, 0), by: 32)
                then()
                groups("head_pick", [(headCand, 0), (headIds, 0), (headLogits, 0), ctrl,
                                     (token, home * 4), (pooling ? pickOutput! : generated, log * 4)],
                       HeadPickArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP)), 1, by: 256)
            } else {
                each("argmax_final", [at("best"), (token, home * 4), (pooling ? pickOutput! : generated, 0)],
                     SIMD2<UInt32>(UInt32(Self.headParts), p32(log)), 1)
            }
        }
        enc.endEncoding()
        return cb
    }
    private func p32(_ x: Int) -> UInt32 { UInt32(x) }

    func floats(_ name: String, _ n: Int) -> UnsafeBufferPointer<Float> {
        let r = at(name)
        return UnsafeBufferPointer(start: (r.0.contents() + r.1).assumingMemoryBound(to: Float.self), count: n)
    }
    /// The last hidden state, from the scratch copy of token t of a chunk.
    func finalState(_ t: Int) -> Slice<UnsafeBufferPointer<Float>> {
        let r = at("y"), p = r.0.contents() + r.1 + t * arena.size
        return UnsafeBufferPointer(start: p.assumingMemoryBound(to: Float.self), count: H)[0..<H]
    }
    var arenaBytes: Int { arena.size }  // LAB
    var sets: [[String: MTLComputePipelineState]] = [[:], [:]]
    var form = 1 { didSet { pipes = sets[form] } }
    func lab(_ old: String) {
        sets[1] = pipes
        let lib = try! device.makeLibrary(URL: URL(fileURLWithPath: old))
        for name in pipes.keys where lib.functionNames.contains(name) { sets[0][name] = try! device.makeComputePipelineState(function: lib.makeFunction(name: name)!) }
        if let only = ProcessInfo.processInfo.environment["LAB_ONLY"]?.split(separator: ",").map(String.init) {
            for name in pipes.keys where !only.contains(name) { if let p = sets[0][name] { sets[1][name] = p } }
        }
    }
    func setToken(_ id: Int) { token.contents().storeBytes(of: UInt32(id), toByteOffset: lane * 4, as: UInt32.self) }
}

/// Temperature and seed. A step picks the token with the highest cap(logit) / T + noise(token, position, seed), which draws it
/// from the model's own distribution. The noise depends on nothing else, so guessing ahead and kept caches change no token.
/// Proof that the output screen stays exact: lean/spec/IxSpec/NoisyScreen.lean.
struct Sampling {
    var seed: UInt32
    let invT: Float
    /// What the _final kernels read: NoiseArgs in kernels/gumbel.h.
    struct Args { let pos, seed: UInt32; let invT: Float }

    /// The kernels that add temperature and noise. Each takes Args after its usual arguments.
    static let kernels = ["head_screen5f", "head_screen_x2", "head_screen_x3", "head_screen_x4", "head_screen_x8",
                          "head_gather", "head_full_fallback", "argmax_part", "draft_pick"].map { $0 + "_final" }

    /// The name of the kernel that picks with noise, after binding its arguments at `index`. Without sampling: the kernel itself.
    /// pos: absolute position of the token that is chosen, so one more than that of the token just read.
    static func bind(_ sampling: Sampling?, _ kernel: String, _ enc: MTLComputeCommandEncoder, at index: Int, pos: Int) -> String {
        guard let sampling else { return kernel }
        var args = Args(pos: UInt32(pos), seed: sampling.seed, invT: sampling.invT)
        enc.setBytes(&args, length: MemoryLayout<Args>.size, index: index)
        return kernel + "_final"
    }
}
