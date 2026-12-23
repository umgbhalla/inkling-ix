// The published DFlash2 drafter: 7 guesses per call (ref/ixref/dflash2.py, kernels/drafter.metal).
// Its arithmetic may be as rough as we like. A wrong guess costs time, never a token.
import Foundation
import Metal

final class Drafter {
    typealias Ref = (MTLBuffer, Int)
    static let slots = 8

    /// What differs between the published DFlash2 drafters. Sizes come from the file, the rest from its config.json.
    struct Shape {
        let layers, heads, gate: Int  // query heads; rows of the MLP
        /// taps[v]: which feature the residual stream after visit v is. -1 is the embedding. The last hidden state comes last.
        let taps: [Int: Int]
        let mask: UInt32
        let window: Int, theta: Float
        /// Context rows are counted back from each slot, not from the anchor.
        let sliding: Bool
        /// First slot that guesses. 0: the anchor's own slot does.
        let first: Int
        /// The slots read normed embeddings, as the target does.
        let normed: Bool
        /// Bound on the candidates' scores, 0 for none.
        let softcap: Float
        /// How often a guess is right, by confidence (DraftPace.edges).
        let right: [Double]
        var parts: Int { taps.count + 1 }

        static let incoai = Shape(layers: 5, heads: 32, gate: 6912, taps: [4: 0, 22: 1, 40: 2], mask: 200_056, window: 2048, theta: 10_000,
                                  sliding: false, first: 1, normed: true, softcap: 30,
                                  right: DraftPace.measured)
        static let redhat = Shape(layers: 3, heads: 24, gate: 9216, taps: [-1: 0, 40: 1, 41: 2, 46: 3], mask: 200_058, window: 1024, theta: 1_000_000,
                                  sliding: true, first: 0, normed: false, softcap: 0,
                                  right: [0.24, 0.29, 0.4, 0.42, 0.53, 0.62, 0.71, 0.81, 0.88, 0.92, 0.97])
    }
    let shape: Shape
    var taps: [Int: Int] { shape.taps }
    private static let featRows = 512, kvRows = 4096, buckets = 1024  // FEATS, ROWS, BUCKETS in kernels/drafter.metal
    private let rowFloats: Int  // a token's features, two hidden states, keys, values
    private let w: Weights, target: Weights, pipes: [String: MTLComputePipelineState], queue: MTLCommandQueue
    /// Rank-512 stand-in for the output head (build_drafter.py): 512 directions x H, then every row x 512, bf16.
    static let rank = 512, headRows = (VOCAB + 15) / 16 * 16
    private let feats, keys, values, scratch, ids, best, out, rough: MTLBuffer
    private let candIds, scoreA, outB, scoreB, noiseG: MTLBuffer
    private var arena = Arena()
    private var cb: MTLCommandBuffer!
    private var enc: MTLComputeCommandEncoder!
    /// Set to time every stage of the next draft, as in Engine.
    var profile: Profile?
    /// Tokens whose features are in the drafter's own cache.
    private(set) var ready = 0

    init(path: String, rough table: String, engine: Engine) {
        w = Weights(path, engine.device, prefix: "")
        guard let shape = [Shape.incoai, .redhat].first(where: { [w] s in
            w.shape("fc.weight") == [H, s.parts * H] && w.shape("layers.0.mlp.up_proj.weight") == [s.gate, H]
        }) else { fatalError("\(path) is neither of the two drafters this engine knows") }
        self.shape = shape
        rowFloats = (shape.parts + 2) * H + 2 * 1024
        (target, pipes, queue) = (engine.w, engine.pipes, engine.queue)
        for (name, n) in [("x", H), ("h", H), ("delta", 576), ("c", H), ("q", 4096), ("k", 1024), ("v", 1024), ("o", 4096),
                          ("a", H), ("gate", shape.gate), ("up", shape.gate), ("code", 256), ("few", Self.rank), ("rough", Self.headRows)] { arena.add(name, n) }
        func make(_ bytes: Int) -> MTLBuffer { engine.device.makeBuffer(length: bytes, options: .storageModeShared)! }
        feats = make((Self.featRows + 16) * rowFloats * 4)  // gemm works on whole groups of 16 tokens
        keys = make(shape.layers * Self.kvRows * 2048)
        values = make(shape.layers * Self.kvRows * 2048)
        scratch = make(arena.size * Self.slots)
        ids = make(Self.slots * 4)
        best = make((Self.slots - 1) * Self.buckets * 8)
        out = make((Self.slots - 1) * 8)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: table)), data.count == (H + Self.headRows) * Self.rank * 2 else {
            fatalError("missing or wrong \(table); build it with engine/build_drafter.py")
        }
        candIds = make((Self.slots - 1) * 16 * 4)
        scoreA = make((Self.slots - 1) * 16 * 4)
        outB = make(Self.slots * 4)
        scoreB = make((Self.slots - 1) * 16 * 4)
        noiseG = make((Self.slots - 1) * 16 * 4)
        rough = make(data.count)
        data.withUnsafeBytes { _ = memcpy(rough.contents(), $0.baseAddress!, data.count) }
    }

    // MARK: context

    /// Store part of the features of `count` tokens from position pos on. x: one row per token, stride floats apart.
    func keep(_ enc: MTLComputeCommandEncoder, _ x: Ref, stride: Int, part: Int, pos: Int, count: Int) {
        self.enc = enc
        threads("draft_keep", [x, (feats, 0)], u32(stride, rowFloats, pos, part), H, count)
    }

    /// Bring the drafter's cache up to token n. Only for tokens that are final.
    func read(_ enc: MTLComputeCommandEncoder, to n: Int) {
        self.enc = enc
        while ready < n {
            let row = ready % Self.featRows, count = min(n - ready, Self.featRows - row, KVLayout.chunk)
            func at(_ floats: Int) -> Ref { (feats, (row * rowFloats + floats) * 4) }
            let n = shape.parts * H, raw = at(n), h = at(n + H), k = at(n + 2 * H), v = at(n + 2 * H + 1024)
            gemm("fc.weight", at(0), raw, rows: H, cols: shape.parts * H, stride: rowFloats, count)
            then()
            for t in 0..<count { norm(raw, "hidden_norm.weight", h, stride: rowFloats, t) }
            for i in 0..<shape.layers {
                then()
                store(i, h, k, v, stride: rowFloats, pos: ready, count)
            }
            then()
            ready += count
        }
    }
    /// Before a step that checks guesses from position n on. Such steps store features but do not read them, so a long run
    /// of them would overwrite rows that were never read.
    func makeRoom(at n: Int) {
        guard n + KVLayout.draft - ready > Self.featRows else { return }
        cb = queue.makeCommandBuffer()!
        open()
        read(enc, to: n)
        enc.endEncoding()
        cb.commit()
    }
    private func store(_ i: Int, _ h: Ref, _ k: Ref, _ v: Ref, stride: Int, pos: Int, _ count: Int) {
        let p = "layers.\(i).self_attn."
        gemm(p + "k_proj.weight", h, k, rows: 1024, stride: stride, count)
        gemm(p + "v_proj.weight", h, v, rows: 1024, stride: stride, count)
        then()
        groups("draft_kv", [k, v, weight(p + "k_norm.weight"), cache(keys, i), cache(values, i)], turn(stride, pos), 8, count)
    }
    private func turn(_ stride: Int, _ pos: Int) -> [UInt32] { u32(stride, pos) + [shape.theta.bitPattern] }
    private func cache(_ b: MTLBuffer, _ layer: Int) -> Ref { (b, layer * Self.kvRows * 2048) }

    // MARK: drafting

    /// Start seven guesses after token `anchor` at position n, whose predecessors are all final.
    func start(after anchor: Int, at n: Int, temp: Float = 0, seed: UInt32 = 0) {
        let slot = ids.contents().bindMemory(to: UInt32.self, capacity: Self.slots)
        for t in 0..<Self.slots { slot[t] = t == 0 ? UInt32(anchor) : shape.mask }
        let all = Self.slots, s = arena.size / 4
        cb = queue.makeCommandBuffer()!
        open()
        read(enc, to: n)
        for t in 0..<all { threads("embed", [(target.buffer, target["embed.weight"]), (ids, t * 4), at(shape.normed ? "h" : "x", t)], [], H, 1) }
        if shape.normed { then() }
        for t in 0..<(shape.normed ? all : 0) { groups("rms_norm", [at("h", t), (target.buffer, target["embed_norm.weight"]), at("x", t)], [], 1, 1, by: 256) }
        for i in 0..<shape.layers {
            let p = "layers.\(i).", a = p + "self_attn."
            then()
            wrapped(p + "input_layernorm.weight", p + "attention_conv") {
                gemm(a + "q_proj.weight", at("c"), at("o"), rows: shape.heads * 128, stride: s, all)
                store(i, at("c"), at("k"), at("v"), stride: s, pos: n, all)
                groups("draft_query", [at("o"), weight(a + "q_norm.weight"), at("q")], turn(s, n), shape.heads, all)
                then()
                groups("draft_attention", [at("q"), cache(keys, i), cache(values, i), at("o")], u32(s, n, shape.window, shape.sliding ? 1 : 0, shape.heads / 8), shape.heads, all)
                then()
                gemm(a + "o_proj.weight", at("o"), at("a"), rows: H, cols: shape.heads * 128, stride: s, all)
            }
            then()
            wrapped(p + "post_attention_layernorm.weight", p + "mlp_conv") {
                gemm(p + "mlp.gate_proj.weight", at("c"), at("gate"), rows: shape.gate, stride: s, all)
                gemm(p + "mlp.up_proj.weight", at("c"), at("up"), rows: shape.gate, stride: s, all)
                then()
                threads("draft_silu", [at("gate"), at("up"), at("gate")], u32(s), shape.gate, all)
                then()
                gemm(p + "mlp.down_proj.weight", at("gate"), at("a"), rows: H, cols: shape.gate, stride: s, all)
            }
        }
        then()
        let first = shape.first
        for t in 0..<all { norm(at("x"), "norm.weight", at("h"), stride: s, t) }
        then()
        gemm("candidate_selector.hidden_projection.weight", at("h"), at("code"), rows: 256, stride: s, all)
        gemm((rough, 0), at("h"), at("few"), rows: Self.rank, stride: s, all)
        then()
        gemm((rough, Self.rank * H * 2), at("few"), at("rough"), rows: Self.headRows, cols: Self.rank, stride: s, all)
        then()
        threads("draft_bucket", [at("rough", first), (best, 0)], u32(s, VOCAB), Self.buckets, all - 1)
        then()
        groups("draft_exact", [(best, 0), (target.buffer, target["unembed.weight"]), at("h", first)], u32(s), Self.buckets, all - 1)
        then()
        groups("draft_pick", [(best, 0), (target.buffer, target["unembed.weight"]), at("h", first), at("code", first),
                              weight("candidate_selector.predecessor_codebook"), weight("candidate_selector.successor_codebook"),
                              (ids, 0), (out, 0), (candIds, 0), (scoreA, 0)],
               u32(s) + [shape.softcap.bitPattern], 1, 1, by: 512)
        if temp > 0 {
            let invT = Float(1.0) / temp
            groups("draft_pick_noisy", [(best, 0), (target.buffer, target["unembed.weight"]), at("h", first), at("code", first),
                                        weight("candidate_selector.predecessor_codebook"), weight("candidate_selector.successor_codebook"),
                                        (ids, 0), (outB, 0), (scoreB, 0), (noiseG, 0)],
                   u32(s) + [shape.softcap.bitPattern, UInt32(n + 1), seed, invT.bitPattern, UInt32(1)], 1, 1, by: 512)
        }
        enc.endEncoding()
        cb.commit()
    }
    func finish() -> (ids: [Int], confidence: [Float], gpu: Double) {
        cb.waitUntilCompleted()
        if let error = cb.error { fatalError("drafter: \(error)") }
        let r = out.contents().bindMemory(to: UInt32.self, capacity: 14)
        return ((0..<7).map { Int(r[$0]) }, (7..<14).map { Float(bitPattern: r[$0]) }, cb.gpuEndTime - cb.gpuStartTime)
    }

    /// norm -> conv -> sublayer (reads "c", writes "a") -> conv -> added to the stream.
    private func wrapped(_ gain: String, _ conv: String, _ sublayer: () -> Void) {
        let s = arena.size / 4
        for t in 0..<Self.slots { norm(at("x"), gain, at("h"), stride: s, t) }
        then()
        gemm(conv + ".kernel_projection.weight", at("h"), at("delta"), rows: 576, stride: s, Self.slots)
        then()
        threads("draft_conv", [at("h"), weight(conv + ".base_kernel"), at("delta"), at("c")], u32(s, 0), H, Self.slots)
        then()
        sublayer()
        then()
        threads("draft_conv", [at("a"), weight(conv + ".base_kernel", 2 * H * 2), at("delta", floats: 288), at("x")], u32(s, 1), H, Self.slots)
    }

    // MARK: encoding helpers

    private func at(_ name: String, _ t: Int = 0, floats: Int = 0) -> Ref { (scratch, arena.offsets[name]! + t * arena.size + floats * 4) }
    private func weight(_ name: String, _ bytes: Int = 0) -> Ref { (w.buffer, w[name] + bytes) }
    private func u32(_ v: Int...) -> [UInt32] { v.map(UInt32.init) }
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
    private func bind(_ kernel: String, _ buffers: [Ref], _ args: [UInt32]) {
        enc.setComputePipelineState(pipes[kernel]!)
        profile?.add(kernel)
        for (i, b) in buffers.enumerated() { enc.setBuffer(b.0, offset: b.1, index: i) }
        if !args.isEmpty { enc.setBytes(args, length: args.count * 4, index: buffers.count) }
    }
    private func threads(_ kernel: String, _ buffers: [Ref], _ args: [UInt32], _ n: Int, _ rows: Int) {
        bind(kernel, buffers, args)
        enc.dispatchThreads(MTLSize(width: n, height: rows, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    private func groups(_ kernel: String, _ buffers: [Ref], _ args: [UInt32], _ x: Int, _ y: Int, by threads: Int = 32) {
        bind(kernel, buffers, args)
        enc.dispatchThreadgroups(MTLSize(width: x, height: y, depth: 1), threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    }
    private func norm(_ x: Ref, _ gain: String, _ y: Ref, stride: Int, _ t: Int) {
        groups("rms_norm", [(x.0, x.1 + t * stride * 4), weight(gain), (y.0, y.1 + t * stride * 4)], [], 1, 1, by: 256)
    }
    private func gemm(_ name: String, _ x: Ref, _ y: Ref, rows: Int, cols: Int = H, stride: Int, _ count: Int) {
        profile?.add(name.split(separator: ".").suffix(2).joined(separator: "."))
        gemm(weight(name), x, y, rows: rows, cols: cols, stride: stride, count)
    }
    private func gemm(_ matrix: Ref, _ x: Ref, _ y: Ref, rows: Int, cols: Int = H, stride: Int, _ count: Int) {
        let args = u32(cols, 1, stride, count)
        if count <= 8 { return groups("gemm_step", [matrix, x, y], args, rows / 16, 1, by: 512) }
        groups("gemm_32", [matrix, x, y], args, rows / 32, (count + 15) / 16)
    }
    /// Probe-only: clear feature/KV rings and ready count between texts.
    func reset() {
        for b in [feats, keys, values, scratch, best, out, candIds, scoreA, outB, scoreB, noiseG] { memset(b.contents(), 0, b.length) }
        ready = 0
    }
    /// Probe-only: stock greedy chain's shortlist ids and per-candidate selector scores (post-reduction).
    func dumpA() -> (ids: [UInt32], scores: [Float]) {
        let ip = candIds.contents().bindMemory(to: UInt32.self, capacity: (Self.slots - 1) * 16)
        let sp = scoreA.contents().bindMemory(to: Float.self, capacity: (Self.slots - 1) * 16)
        return (Array(UnsafeBufferPointer(start: ip, count: (Self.slots - 1) * 16)),
                Array(UnsafeBufferPointer(start: sp, count: (Self.slots - 1) * 16)))
    }
    /// Probe-only: noisy chain's picks, per-candidate selector scores, and per-candidate Gumbel G.
    func dumpB() -> (ids: [UInt32], scores: [Float], g: [Float]) {
        let ip = outB.contents().bindMemory(to: UInt32.self, capacity: Self.slots)
        let sp = scoreB.contents().bindMemory(to: Float.self, capacity: (Self.slots - 1) * 16)
        let gp = noiseG.contents().bindMemory(to: Float.self, capacity: (Self.slots - 1) * 16)
        return (Array(UnsafeBufferPointer(start: ip, count: Self.slots - 1)),
                Array(UnsafeBufferPointer(start: sp, count: (Self.slots - 1) * 16)),
                Array(UnsafeBufferPointer(start: gp, count: (Self.slots - 1) * 16)))
    }
    /// The 7 hidden rows of the last draft, for build_drafter.py.
    var hidden: Data {
        (shape.first..<shape.first + Self.slots - 1).reduce(into: Data()) { d, t in let r = at("h", t); d.append(Data(bytes: r.0.contents() + r.1, count: H * 4)) }
    }
}
