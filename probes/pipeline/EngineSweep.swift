// Each live block keeps the embedding, prelude and last two core residuals.
// These are the only residuals needed to advance any block by one pass.
final class Carry {
    static let rows = 7
    static let stride = 4 * H * 4
    let buffer: MTLBuffer

    init(_ device: MTLDevice) {
        buffer = device.makeBuffer(length: 16 * Self.rows * Self.stride, options: .storageModePrivate)!
    }
}

private struct Work {
    let block: Block
    let side: Int
    let adapted: Bool

    var ticket: Int { block.ticket + (adapted ? 8 : 0) }
    var depth: Int { block.depth + 1 }
    var earlyLane: Int { 3 * side + 1 }
    var lane: Int { depth > 1 ? 0 : 3 * side + (adapted ? 1 : 0) }
    var codaLane: Int { depth == 1 ? earlyLane : depth == 2 ? 2 : 0 }

    func run(at row: Int, coda: Bool = false) -> Run {
        Run(row: row, pos: block.pos, count: block.ids.count, lane: coda ? codaLane : lane,
            depth: depth, adapted: adapted)
    }

    func offset(_ i: Int) -> Int { (ticket * Carry.rows + i) * Carry.stride }
}

private extension Array where Element == Work {
    func runs(coda: Bool = false) -> [Run] {
        var row = 0
        return map { w in
            defer { row += w.block.ids.count }
            return w.run(at: row, coda: coda)
        }
    }
    var rows: Int { reduce(0) { $0 + $1.block.ids.count } }
}

struct Timings: Codable {
    var gpuMS = 0.0, encodeMS = 0.0, waitMS = 0.0
    var byStage = [String: Double]()
    var verifyMS = 0.0, fillMS = 0.0
    var verifyGPU = 0.0, fillGPU = 0.0
    var checkedTicks = 0, guessTicks = 0, jointTicks = 0
    var guessMS = 0.0, guessGPU = 0.0

    mutating func observe(_ buffers: [(String, MTLCommandBuffer)], _ start: Double,
                          _ submitted: Double, _ finished: Double, check: Bool, guess: Bool) {
        encodeMS += submitted - start
        waitMS += finished - submitted
        var high = 0.0, gpu = 0.0
        for (stage, cmd) in buffers {
            guard cmd.status == .completed else { fatalError("Metal failed \(stage) \(String(describing: cmd.error))") }
            let ms = max(0, cmd.gpuEndTime - max(high, cmd.gpuStartTime)) * 1000
            high = max(high, cmd.gpuEndTime)
            byStage[stage, default: 0] += ms
            gpu += ms
        }
        gpuMS += gpu
        if guess {
            guessTicks += 1
            guessMS += finished - start
            guessGPU += gpu
            if check { jointTicks += 1 }
        }
        if check {
            checkedTicks += 1
            verifyMS += finished - start
            verifyGPU += gpu
        } else {
            fillMS += finished - start
            fillGPU += gpu
        }
    }
}

extension Engine {
    private func blit(_ f: (MTLBlitCommandEncoder) -> Void) {
        enc.endEncoding()
        let copier = cb.makeBlitCommandEncoder()!
        f(copier)
        copier.endEncoding()
        open()
    }

    // The fork writes the same positions as the primary at different tokens.
    // Fork just the shallow visits. The deep verifier never follows two branches.
    private func forkShallow(_ side: Int, _ plan: Plan) {
        blit { copier in
            func duplicate(_ visits: Range<Int>, lane: Int) {
                let src = 3 * side + lane, dst = 3 * (1-side) + lane
                let lo = kv.starts[visits.lowerBound]
                let hi = visits.upperBound == kv.starts.count ? kv.bytes : kv.starts[visits.upperBound]
                for b in [keys, values] {
                    copier.copy(from: b, sourceOffset: src * kv.bytes + lo,
                                to: b, destinationOffset: dst * kv.bytes + lo, size: hi-lo)
                }
                let bytes = Self.historyBytes / 48
                let offset = visits.lowerBound * bytes
                copier.copy(from: history, sourceOffset: src * Self.historyBytes + offset,
                            to: history, destinationOffset: dst * Self.historyBytes + offset, size: visits.count * bytes)
            }
            duplicate(0..<18, lane: 0)
            if plan.adapted { duplicate(0..<18, lane: 1) }
            if plan.earlyCoda { duplicate(42..<48, lane: 1) }
        }
    }

    private func embedRows(_ ids: [Int]) {
        let data = ids.map(UInt32.init)
        let input = device.makeBuffer(bytes: data, length: data.count * 4, options: .storageModeShared)!
        active = 0..<ids.count
        for t in active {
            threads("embed", [weight("embed.weight"), (input, t*4), at("u")], none, H, token: t)
        }
        then()
        norm(at("u"), "embed_norm.weight", slot(0))
        then()
    }

    private func placeRows(_ all: [Work], _ fresh: [Work], _ state: Carry) {
        guard all.count != fresh.count else { return }
        blit { copier in
            let pair = Carry.stride / 2
            var row = 0
            for w in fresh {
                for i in w.block.ids.indices {
                    copier.copy(from: scratch, sourceOffset: row * arena.size + slot(0).1,
                                to: state.buffer, destinationOffset: w.offset(i), size: pair)
                    row += 1
                }
            }
            row = 0
            for w in all {
                for i in w.block.ids.indices {
                    copier.copy(from: state.buffer, sourceOffset: w.offset(i),
                                to: scratch, destinationOffset: row * arena.size + slot(0).1, size: pair)
                    if w.depth > 1 {
                        copier.copy(from: state.buffer, sourceOffset: w.offset(i) + pair,
                                    to: scratch, destinationOffset: row * arena.size + slot(5).1, size: pair)
                    }
                    row += 1
                }
            }
        }
    }

    private func keepRows(_ all: [Work], _ heads: [Work], _ state: Carry) {
        blit { copier in
            var row = 0
            for w in all {
                for i in w.block.ids.indices {
                    if w.depth < 3 && !w.adapted || heads.contains(where: { $0.ticket == w.ticket }) {
                        copier.copy(from: scratch, sourceOffset: row * arena.size + slot(0).1,
                                    to: state.buffer, destinationOffset: w.offset(i), size: Carry.stride)
                    }
                    row += 1
                }
            }
            row = 0
            for w in heads {
                for i in w.block.ids.indices {
                    copier.copy(from: state.buffer, sourceOffset: w.offset(i),
                                to: scratch, destinationOffset: row * arena.size + slot(0).1, size: Carry.stride)
                    row += 1
                }
            }
        }
    }

    // The same exact shortlist and dense fallback used by Engine.encode. Picks
    // live in a transient row log, never in the committed sequence.
    private func readHeads(_ range: Range<Int>, codaEnd: Int) {
        guard !range.isEmpty else { return }
        for (rows, source) in [(range.lowerBound..<codaEnd, [0,1,2,3,4]), (codaEnd..<range.upperBound, [0,1,2,3])] {
            if rows.isEmpty { continue }
            active = rows
            attnResNorm(source, weight("attn_res.output_query"), "norm.weight", at("y"))
        }
        then()
        var batch = 0..<0, screen = false
        for t in range {
            if t > range.lowerBound { then() }
            if !batch.contains(t) {
                let n = min(8, range.upperBound - t)
                screen = headAvailable && n < 4
                batch = t..<(t + (screen ? Self.screenWidth(min(n, headBatch)) : n))
                active = batch
                if screen { screenHeads() } else { fullHeads() }
            }
            active = t..<t+1
            if screen {
                let i = t - batch.lowerBound
                let low = (headLow, i * VOCAB * 4), high = (headHigh, i * VOCAB * 4)
                let ctrl = (headCtrl, i * 20)
                groups("head_reduce_max", [low, (headPartial, 0), ctrl, (headFargs, 0)],
                       HeadReduceArgs(rows: UInt32(VOCAB)), 128, by: 256)
                then()
                groups("head_compact", [high, (headPartial, 0), (headIds, 0), ctrl, low, (headFargs, 0)],
                       HeadCompactArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP), ng: 128), 128, by: 256)
                then()
                indirect("head_gather", [weight("unembed.weight"), at("y"), (headIds, 0), ctrl, (headCand, 0)],
                         HeadGatherArgs(cols: UInt32(H)), ctrl, by: 32)
                then()
                indirect("head_full_fallback", [weight("unembed.weight"), at("y"), (headLogits, 0), ctrl],
                         HeadFallbackArgs(cols: UInt32(H), cap: UInt32(HEAD_CAP)), (headFargs, 0), by: 32)
                then()
                groups("head_pick", [(headCand, 0), (headIds, 0), (headLogits, 0), ctrl, (token, 0), (generated, t*4)],
                       HeadPickArgs(rows: UInt32(VOCAB), cap: UInt32(HEAD_CAP)), 1, by: 256)
            } else {
                each("argmax_final", [at("best"), (token, 0), (generated, 0)],
                     SIMD2<UInt32>(UInt32(Self.headParts), p32(t)), 1)
            }
        }
    }

    private func pick(_ row: Int) -> Int {
        Int(generated.contents().load(fromByteOffset: row*4, as: UInt32.self))
    }

    // Prefill all histories, including the proposal coda. Coda only writes R4.
    // The LoRA stream also has its own prelude and first core pass.
    func prime(_ ids: [Int], _ plan: Plan, _ overlay: Weights?) -> Int {
        var first = -1
        for pos in stride(from: 0, to: ids.count, by: chunk) {
            autoreleasepool {
                let n = min(chunk, ids.count - pos), last = pos + n == ids.count
                func rows(_ d: Int, lane: Int = 0, adapted: Bool = false) -> [Run] {
                    [Run(row: 0, pos: pos, count: n, lane: lane, depth: d, adapted: adapted)]
                }
                cb = queue.makeCommandBuffer()!
                open()
                embedRows(Array(ids[pos..<pos+n]))
                if plan.adapted {
                    let draft = rows(1, lane: 1, adapted: true)
                    waveLayers(VisitPlan.prelude, draft, overlay)
                    waveLayers(VisitPlan.core, draft, overlay)
                    waveLayers(VisitPlan.coda, draft, overlay)
                    then()
                }
                waveLayers(VisitPlan.prelude, rows(1))
                waveLayers(VisitPlan.core, rows(1))
                if plan.earlyCoda && !plan.adapted && plan.draftDepth == 1 {
                    waveLayers(VisitPlan.coda, rows(1, lane: 1))
                }
                waveLayers(VisitPlan.core, rows(2), bank: [2,3], pair: [5,6])
                if plan.earlyCoda && (plan.fork || plan.draftDepth == 2) {
                    waveLayers(VisitPlan.coda, rows(2, lane: 2), pair: [5,6])
                }
                waveLayers(VisitPlan.core, rows(3))
                waveLayers(VisitPlan.coda, rows(3))
                if last { readHeads(n-1..<n, codaEnd: n) }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                precondition(cb.status == .completed)
                if last { first = pick(n-1) }
                active = 0..<1
            }
        }
        return first
    }

    func advance(_ step: Sweep, _ plan: Plan, _ state: Carry, _ overlay: Weights?,
                 detail: Bool, timings: inout Timings) -> Picks {
        let start = nowMS()
        var buffers: [(String, MTLCommandBuffer)] = []
        func boundary(_ stage: String, last: Bool = false) {
            if !detail && !last { return }
            enc.endEncoding()
            buffers.append((detail ? stage : "joint", cb))
            cb.commit()
            if !last { cb = queue.makeCommandBuffer()!; open() }
        }
        let base = step.all.map { b in
            Work(block: b, side: b.ticket == step.alternate?.ticket ? 1-step.side : step.side, adapted: false)
        }
        let extra = plan.adapted ? base.filter { $0.depth == 1 }.map { Work(block: $0.block, side: $0.side, adapted: true) } : []
        let all = base + extra, fresh = all.filter { $0.depth == 1 }
        let heads = all.filter { plan.needsExit($0.depth) && ($0.depth != 1 || $0.adapted == plan.adapted) }
        let coda = heads.filter { $0.depth == 3 || plan.earlyCoda }
        precondition(all.rows <= chunk && all.rows <= KVLayout.draft)
        cb = queue.makeCommandBuffer()!
        open()
        if step.alternate != nil { forkShallow(step.side, plan) }
        if !fresh.isEmpty {
            embedRows(fresh.flatMap { $0.block.ids })
            waveLayers(VisitPlan.prelude, fresh.runs(), overlay)
        }
        placeRows(all, fresh, state)
        boundary("prelude+fork+load")
        waveLayers(VisitPlan.core, all.runs(), overlay)
        keepRows(all, heads, state)
        boundary("core+save")
        waveLayers(VisitPlan.coda, coda.runs(coda: true), overlay)
        boundary("coda")
        readHeads(0..<heads.rows, codaEnd: coda.rows)
        boundary("head", last: true)
        active = 0..<1
        let submitted = nowMS()
        cb.waitUntilCompleted()
        timings.observe(buffers, start, submitted, nowMS(), check: step.verifies,
                        guess: heads.contains { $0.depth < 3 })
        var out = Picks(), row = 0
        for w in heads {
            let n = w.block.ids.count
            out.byTicket[w.block.ticket] = (row..<row+n).map(pick)
            row += n
        }
        return out
    }
}
