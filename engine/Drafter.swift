// The published DFlash2 drafter: 7 guesses per call (ref/ixref/dflash2.py, kernels/drafter.metal).
// Its arithmetic may be as rough as we like. A wrong guess costs time, never a token.
import Foundation
import Metal

final class Drafter {
    typealias Ref = (MTLBuffer, Int)
    static let slots = 8, layers = 5, mask: UInt32 = 200_056
    /// Residual stream before these visits is what the drafter reads, plus the last hidden state.
    static let taps = [4: 0, 22: 1, 40: 2]
    private static let featRows = 512, kvRows = 4096, buckets = 1024  // FEATS, ROWS, BUCKETS in kernels/drafter.metal
    private static let rowFloats = 6 * H + 2 * 1024  // a token's 4 features, two hidden states, keys, values
    private let w: Weights, target: Weights, pipes: [String: MTLComputePipelineState], queue: MTLCommandQueue
    /// Rank-512 stand-in for the output head (build_drafter.py): 512 directions x H, then every row x 512, bf16.
    static let rank = 512, headRows = (VOCAB + 15) / 16 * 16
    private let feats, keys, values, scratch, ids, best, out, rough: MTLBuffer
    private var arena = Arena()
    private var cb: MTLCommandBuffer!
    private var enc: MTLComputeCommandEncoder!
    /// Set to time every stage of the next draft, as in Engine.
    var profile: Profile?
    /// Tokens whose features are in the drafter's own cache.
    private(set) var ready = 0

    init(path: String, rough table: String, engine: Engine) {
        w = Weights(path, engine.device, prefix: "")
        (target, pipes, queue) = (engine.w, engine.pipes, engine.queue)
        for (name, n) in [("x", H), ("h", H), ("delta", 576), ("c", H), ("q", 4096), ("k", 1024), ("v", 1024), ("o", 4096),
                          ("a", H), ("gate", 6912), ("up", 6912), ("code", 256), ("few", Self.rank), ("rough", Self.headRows)] { arena.add(name, n) }
        func make(_ bytes: Int) -> MTLBuffer { engine.device.makeBuffer(length: bytes, options: .storageModeShared)! }
        feats = make((Self.featRows + 16) * Self.rowFloats * 4)  // gemm works on whole groups of 16 tokens
        keys = make(Self.layers * Self.kvRows * 2048)
        values = make(Self.layers * Self.kvRows * 2048)
        scratch = make(arena.size * Self.slots)
        ids = make(Self.slots * 4)
        best = make((Self.slots - 1) * Self.buckets * 8)
        out = make((Self.slots - 1) * 8)
        guard let data = try? Data(contentsOf: URL(fileURLWithPath: table)), data.count == (H + Self.headRows) * Self.rank * 2 else {
            fatalError("missing or wrong \(table); build it with engine/build_drafter.py")
        }
        rough = make(data.count)
        data.withUnsafeBytes { _ = memcpy(rough.contents(), $0.baseAddress!, data.count) }
    }

    // MARK: context

    /// Store part of the features of `count` tokens from position pos on. x: one row per token, stride floats apart.
    func keep(_ enc: MTLComputeCommandEncoder, _ x: Ref, stride: Int, part: Int, pos: Int, count: Int) {
        self.enc = enc
        threads("draft_keep", [x, (feats, 0)], u32(stride, Self.rowFloats, pos, part), H, count)
    }

    /// Bring the drafter's cache up to token n. Only for tokens that are final.
    func read(_ enc: MTLComputeCommandEncoder, to n: Int) {
        self.enc = enc
        while ready < n {
            let row = ready % Self.featRows, count = min(n - ready, Self.featRows - row, KVLayout.chunk)
            func at(_ floats: Int) -> Ref { (feats, (row * Self.rowFloats + floats) * 4) }
            let raw = at(4 * H), h = at(5 * H), k = at(6 * H), v = at(6 * H + 1024)
            gemm("fc.weight", at(0), raw, rows: H, cols: 4 * H, stride: Self.rowFloats, count)
            then()
            for t in 0..<count { norm(raw, "hidden_norm.weight", h, stride: Self.rowFloats, t) }
            for i in 0..<Self.layers {
                then()
                store(i, h, k, v, stride: Self.rowFloats, pos: ready, count)
            }
            then()
            ready += count
        }
    }
    private func store(_ i: Int, _ h: Ref, _ k: Ref, _ v: Ref, stride: Int, pos: Int, _ count: Int) {
        let p = "layers.\(i).self_attn."
        gemm(p + "k_proj.weight", h, k, rows: 1024, stride: stride, count)
        gemm(p + "v_proj.weight", h, v, rows: 1024, stride: stride, count)
        then()
        groups("draft_kv", [k, v, weight(p + "k_norm.weight"), cache(keys, i), cache(values, i)], u32(stride, pos), 8, count)
    }
    private func cache(_ b: MTLBuffer, _ layer: Int) -> Ref { (b, layer * Self.kvRows * 2048) }

    // MARK: drafting

    /// Start seven guesses after token `anchor` at position n, whose predecessors are all final.
    func start(after anchor: Int, at n: Int) {
        let slot = ids.contents().bindMemory(to: UInt32.self, capacity: Self.slots)
        for t in 0..<Self.slots { slot[t] = t == 0 ? UInt32(anchor) : Self.mask }
        let all = Self.slots, s = arena.size / 4
        cb = queue.makeCommandBuffer()!
        open()
        read(enc, to: n)
        for t in 0..<all { threads("embed", [(target.buffer, target["embed.weight"]), (ids, t * 4), at("h", t)], [], H, 1) }
        then()
        for t in 0..<all { groups("rms_norm", [at("h", t), (target.buffer, target["embed_norm.weight"]), at("x", t)], [], 1, 1, by: 256) }
        for i in 0..<Self.layers {
            let p = "layers.\(i).", a = p + "self_attn."
            then()
            wrapped(p + "input_layernorm.weight", p + "attention_conv") {
                gemm(a + "q_proj.weight", at("c"), at("o"), rows: 4096, stride: s, all)
                store(i, at("c"), at("k"), at("v"), stride: s, pos: n, all)
                groups("draft_query", [at("o"), weight(a + "q_norm.weight"), at("q")], u32(s, n), 32, all)
                then()
                groups("draft_attention", [at("q"), cache(keys, i), cache(values, i), at("o")], u32(s, n), 32, all)
                then()
                gemm(a + "o_proj.weight", at("o"), at("a"), rows: H, cols: 4096, stride: s, all)
            }
            then()
            wrapped(p + "post_attention_layernorm.weight", p + "mlp_conv") {
                gemm(p + "mlp.gate_proj.weight", at("c"), at("gate"), rows: 6912, stride: s, all)
                gemm(p + "mlp.up_proj.weight", at("c"), at("up"), rows: 6912, stride: s, all)
                then()
                threads("draft_silu", [at("gate"), at("up"), at("gate")], u32(s), 6912, all)
                then()
                gemm(p + "mlp.down_proj.weight", at("gate"), at("a"), rows: H, cols: 6912, stride: s, all)
            }
        }
        then()
        for t in 1..<all { norm(at("x"), "norm.weight", at("h"), stride: s, t) }
        then()
        gemm("candidate_selector.hidden_projection.weight", at("h"), at("code"), rows: 256, stride: s, all)
        gemm((rough, 0), at("h"), at("few"), rows: Self.rank, stride: s, all)
        then()
        gemm((rough, Self.rank * H * 2), at("few"), at("rough"), rows: Self.headRows, cols: Self.rank, stride: s, all)
        then()
        threads("draft_bucket", [at("rough", 1), (best, 0)], u32(s, VOCAB), Self.buckets, all - 1)
        then()
        groups("draft_exact", [(best, 0), (target.buffer, target["unembed.weight"]), at("h", 1)], u32(s), Self.buckets, all - 1)
        then()
        groups("draft_pick", [(best, 0), (target.buffer, target["unembed.weight"]), at("h", 1), at("code", 1),
                              weight("candidate_selector.predecessor_codebook"), weight("candidate_selector.successor_codebook"),
                              (ids, 0), (out, 0)], u32(s), 1, 1, by: 512)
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
    /// The 7 hidden rows of the last draft, for build_drafter.py.
    var hidden: Data {
        (1..<Self.slots).reduce(into: Data()) { d, t in let r = at("h", t); d.append(Data(bytes: r.0.contents() + r.1, count: H * 4)) }
    }
}
