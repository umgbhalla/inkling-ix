import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 6 || args.count > 7 {
    print("usage: expert_read_probe <model.safetensors> <engine/ix.metallib> <expert_read_probe.metallib> <routes8.txt> <routes4.txt> [rounds=3]")
    exit(2)
}
let modelPath = args[1], engineLibPath = args[2], probeLibPath = args[3]
let routes8Path = args[4], routes4Path = args[5]
let rounds = args.count > 6 ? Int(args[6])! : 3
precondition(rounds >= 1)
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!

let H = 2304, VOCAB = 200058, CAP = 263, CHUNK = 256
let THIN_ROWS = 8, ROW_GROUPS = H / THIN_ROWS
let MAX_VISITS = 44, MAX_EXPERTS = 128
let EXPERT_BYTES = 4_478_976
let TILE_SPAN = 128, TILE_WORDS = 18, CLASSES = 4
let GPU_BUDGET_MS = 700.0

struct ReadArgs { var visit: UInt32; var distinct: UInt32 }
struct TileArgs { var cols: UInt32; var perSlot: UInt32; var stride: UInt32 }
precondition(MemoryLayout<ReadArgs>.size == 8 && MemoryLayout<TileArgs>.size == 12)
precondition(MemoryLayout<UInt32>.size == 4)

// Minimal read-only safetensors owner (same mapping rule as engine/Weights.swift).
final class Weights {
    let buffer: MTLBuffer
    private var offsets: [String: Int] = [:]
    init(_ path: String, _ device: MTLDevice, prefix: String = "model.llm.") {
        let fd = open(path, O_RDONLY)
        precondition(fd >= 0, "cannot open \(path)")
        let size = Int(lseek(fd, 0, SEEK_END)), page = Int(getpagesize())
        let mapped = (size + page - 1) / page * page
        let base = mmap(nil, mapped, PROT_READ, MAP_SHARED, fd, 0)!
        precondition(base != MAP_FAILED, "mmap failed")
        close(fd)
        guard let b = device.makeBuffer(bytesNoCopy: base, length: mapped, options: .storageModeShared,
                                        deallocator: { address, _ in munmap(address, mapped) }) else {
            fatalError("cannot map model")
        }
        buffer = b
        let n = Int(base.load(as: UInt64.self))
        let header = try! JSONSerialization.jsonObject(with: Data(bytes: base + 8, count: n)) as! [String: Any]
        let skip = prefix.count
        for (key, value) in header {
            guard key.hasPrefix(prefix), let t = value as? [String: Any], let o = t["data_offsets"] as? [Int] else { continue }
            offsets[String(key.dropFirst(skip))] = 8 + n + o[0]
        }
    }
    func off(_ name: String) -> Int {
        guard let o = offsets[name] else { fatalError("missing tensor \(name)") }
        return o
    }
}

// Exact arena stride and region offsets for the recorded check (cap 263, one request).
func arenaLayout() -> (bytes: Int, offsets: [String: Int]) {
    let regions: [(String, Int)] = [
        ("R", 8 * H), ("s", 3 * H), ("u", H), ("msg", 4 * H), ("mixed", 4 * H), ("xi", 3 * H),
        ("moe_x", H), ("pair", 8 * H), ("ctl", 4 * 64),
        ("qraw", 3072), ("kraw", 1024), ("vraw", 1024), ("rel", 384), ("gate", 3072), ("sink", 24),
        ("ktap", 32), ("vtap", 32), ("q", 3072), ("bias", 24 * 1024), ("score", 24 * CAP), ("attn", 3072),
        ("parts", 24 * 130 * ((CAP + 4096 - 1) / 4096)),
        ("wo", H), ("zeta", 128), ("ids", 8), ("gamma", 8),
        ("tiles", (3 * TILE_SPAN + (CHUNK * 8 + 128 * 7) / 16) * TILE_WORDS), ("grid", 12),
        ("xq", H), ("h13", 8 * H), ("act", 8 * 1152), ("actq", 8 * 1152), ("rows", 8 * H),
        ("moe_out", H), ("F", H), ("y", H), ("logits", VOCAB), ("best", 512),
    ]
    var offsets: [String: Int] = [:]
    var size = 0
    for (name, floats) in regions {
        offsets[name] = size
        size += (floats * 4 + 255) / 256 * 256
    }
    return (size, offsets)
}
let (arenaBytes, arenaOff) = arenaLayout()
let stride = arenaBytes / 4
precondition(arenaBytes == 1_603_584 && stride == 400_896)

func loadRoutes(_ path: String, width: Int) -> [[UInt32]] {
    let text = try! String(contentsOfFile: path, encoding: .utf8)
    let lines = text.split(whereSeparator: \.isNewline).map(String.init)
    precondition(lines.count == 48, "routes need 48 layer visits")
    return lines.map { line in
        let a = line.split(separator: ",").map { UInt32($0)! }
        precondition(a.count == width * 8)
        return a
    }
}

let weights = Weights(modelPath, dev)
let engineLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: engineLibPath))
let probeLib = try! dev.makeLibrary(URL: URL(fileURLWithPath: probeLibPath))
func pipe(_ lib: MTLLibrary, _ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let pRead13 = pipe(probeLib, "read_w13")
let pRead2 = pipe(probeLib, "read_w2")
let pWarm = pipe(probeLib, "warm_load")
let p8 = pipe(engineLib, "expert_nvfp4_8")
let p4 = pipe(engineLib, "expert_nvfp4_4")
let p2 = pipe(engineLib, "expert_nvfp4_2")

let fp8 = dev.makeBuffer(length: 256 * 4, options: .storageModeShared)!
do {
    let p = fp8.contents().bindMemory(to: Float.self, capacity: 256)
    for b in 0..<256 {
        let e = (b >> 3) & 15, m = Float(b & 7)
        let mag = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
        p[b] = b & 128 != 0 ? -mag : mag
    }
}

// Engine scratch layout for 8 tokens, including the exact per-token stride.
let scratch = dev.makeBuffer(length: arenaBytes * 8, options: .storageModeShared)!
memset(scratch.contents(), 0, scratch.length)
do {
    let base = scratch.contents().bindMemory(to: Float.self, capacity: 8 * stride)
    for t in 0..<8 {
        for i in 0..<H {
            base[arenaOff["xq"]! / 4 + t * stride + i] = Float((i % 17) - 8) * 0.001
        }
        for i in 0..<(8 * 1152) {
            base[arenaOff["actq"]! / 4 + t * stride + i] = Float((i % 19) - 9) * 0.001
        }
    }
}
let out13 = dev.makeBuffer(length: MAX_VISITS * MAX_EXPERTS * ROW_GROUPS * 4, options: .storageModeShared)!
let out2 = dev.makeBuffer(length: MAX_VISITS * MAX_EXPERTS * ROW_GROUPS * 4, options: .storageModeShared)!
memset(out13.contents(), 0, out13.length)
memset(out2.contents(), 0, out2.length)
let distinctBuf = dev.makeBuffer(length: MAX_VISITS * MAX_EXPERTS * 4, options: .storageModeShared)!
memset(distinctBuf.contents(), 0, distinctBuf.length)
let tilesBuf = dev.makeBuffer(length: MAX_VISITS * CLASSES * TILE_SPAN * TILE_WORDS * 4, options: .storageModeShared)!
memset(tilesBuf.contents(), 0, tilesBuf.length)
let gridBuf = dev.makeBuffer(length: MAX_VISITS * CLASSES * 3 * 4, options: .storageModeShared)!
memset(gridBuf.contents(), 0, gridBuf.length)
let gridBase = gridBuf.contents().bindMemory(to: UInt32.self, capacity: MAX_VISITS * CLASSES * 3)

let warmIn = dev.makeBuffer(length: 64 * 1024 * 1024, options: .storageModeShared)!
let warmOut = dev.makeBuffer(length: 1152 * 32 * 4, options: .storageModeShared)!
do {
    let p = warmIn.contents().bindMemory(to: SIMD4<Float>.self, capacity: 64 * 1024 * 1024 / 16)
    for i in 0..<(64 * 1024 * 1024 / 16) {
        let f = Float(i % 1024) * 0.001
        p[i] = SIMD4<Float>(f, f + 0.1, f + 0.2, f + 0.3)
    }
}

var totalGPU = 0.0
func warmOnce(reps: Int) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    e.setComputePipelineState(pWarm)
    e.setBuffer(warmIn, offset: 0, index: 0)
    e.setBuffer(warmOut, offset: 0, index: 1)
    for _ in 0..<reps {
        e.dispatchThreadgroups(MTLSize(width: 1152, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    totalGPU += ms
    return ms
}

// Warm load first and calibrate its reps to about 25 ms.
var warmReps = 1
do {
    let cal = warmOnce(reps: 10)
    let per = max(cal / 10.0, 0.001)
    warmReps = max(1, min(300, Int((25.0 / per).rounded())))
    for _ in 0..<2 {
        let ms = warmOnce(reps: warmReps)
        if ms > 38.0 { warmReps = max(1, Int(Double(warmReps) * 25.0 / ms)); continue }
        if ms < 15.0 { warmReps = min(300, Int(ceil(Double(warmReps) * 25.0 / ms))); continue }
        break
    }
}
print("WARM_CAL reps=\(warmReps) gpu_ms=\(String(format: "%.3f", totalGPU))")

// First 44 of the 48 layer visits are the NVFP4 layers: prelude 0-5, core 6-17 x3, coda 18-19.
let layers44: [Int] = Array(0..<6) + (0..<3).flatMap { _ in Array(6..<18) } + [18, 19]
precondition(layers44.count == 44)

struct Visit {
    let layer: Int
    let distinct: [UInt32]
    let count4: Int
    let count2: Int
}
struct CheckData {
    let width: Int
    let visits: [Visit]
    let distinctTotal: Int
    let tilesTotal: Int
}
func tileList(_ expert: Int, _ items: [UInt32]) -> [UInt32] {
    var t = [UInt32](repeating: 0, count: TILE_WORDS)
    t[0] = UInt32(expert)
    t[1] = UInt32(items.count)
    for i in 0..<16 { t[2 + i] = items[min(i, items.count - 1)] }
    return t
}
func makeCheck(width: Int, routes: [[UInt32]]) -> CheckData {
    var visits: [Visit] = []
    var dTotal = 0, tTotal = 0
    let dBase = distinctBuf.contents().bindMemory(to: UInt32.self, capacity: MAX_VISITS * MAX_EXPERTS)
    let tBase = tilesBuf.contents().bindMemory(to: UInt32.self, capacity: MAX_VISITS * CLASSES * TILE_SPAN * TILE_WORDS)
    for v in 0..<MAX_VISITS {
        let layer = layers44[v]
        let r = routes[v]   // routes[44..<48] are coda layers 20-23 (MXFP8, not in this control)
        var t4: [UInt32] = [], t2: [UInt32] = []
        var distinct: [UInt32] = []
        for e in 0..<MAX_EXPERTS {
            var items: [UInt32] = []
            for token in 0..<width {
                for slot in 0..<8 {
                    let item = UInt32(token * 8 + slot)
                    if Int(r[Int(item)]) == e { items.append(item) }
                }
            }
            if items.isEmpty { continue }
            distinct.append(UInt32(e))
            let users = items.count
            if users > 4 {
                t4 += tileList(e, Array(items[0..<4]))
                let rem = Array(items[4...])
                if users > 6 { t4 += tileList(e, rem) } else { t2 += tileList(e, rem) }
            } else if users > 2 {
                t4 += tileList(e, items)
            } else {
                t2 += tileList(e, items)
            }
        }
        precondition(!distinct.isEmpty && distinct.count <= MAX_EXPERTS)
        for y in 0..<distinct.count { dBase[v * MAX_EXPERTS + y] = distinct[y] }
        let c4 = t4.count / TILE_WORDS, c2 = t2.count / TILE_WORDS
        precondition(c4 <= TILE_SPAN && c2 <= TILE_SPAN)
        // Engine tile layout per visit: classes [16,8,4,2] start at tiles [3,0,1,2]*SPAN.
        for i in 0..<t4.count { tBase[(v * CLASSES * TILE_SPAN + 1 * TILE_SPAN) * TILE_WORDS + i] = t4[i] }
        for i in 0..<t2.count { tBase[(v * CLASSES * TILE_SPAN + 2 * TILE_SPAN) * TILE_WORDS + i] = t2[i] }
        // Engine grid layout per visit: classes [16,8,4,2], each [groups, tiles, 1].
        let g = v * CLASSES * 3
        gridBase[g + 0] = UInt32(H / 16); gridBase[g + 1] = 0; gridBase[g + 2] = 1
        gridBase[g + 3] = UInt32(H / 16); gridBase[g + 4] = 0; gridBase[g + 5] = 1
        gridBase[g + 6] = UInt32(ROW_GROUPS); gridBase[g + 7] = UInt32(c4); gridBase[g + 8] = 1
        gridBase[g + 9] = UInt32(ROW_GROUPS); gridBase[g + 10] = UInt32(c2); gridBase[g + 11] = 1
        visits.append(Visit(layer: layer, distinct: distinct, count4: c4, count2: c2))
        dTotal += distinct.count
        tTotal += c4 + c2
    }
    return CheckData(width: width, visits: visits, distinctTotal: dTotal, tilesTotal: tTotal)
}

func encodeRead(_ e: MTLComputeCommandEncoder, _ v: Int, _ visit: Visit) {
    let p = "layers.\(visit.layer).mlp.experts."
    var args = ReadArgs(visit: UInt32(v), distinct: UInt32(visit.distinct.count))
    e.setComputePipelineState(pRead13)
    e.setBuffer(weights.buffer, offset: weights.off(p + "w13_weight"), index: 0)
    e.setBuffer(weights.buffer, offset: weights.off(p + "w13_weight_scale"), index: 1)
    e.setBuffer(distinctBuf, offset: 0, index: 2)
    e.setBuffer(out13, offset: 0, index: 3)
    e.setBytes(&args, length: MemoryLayout<ReadArgs>.size, index: 4)
    e.dispatchThreadgroups(MTLSize(width: ROW_GROUPS, height: visit.distinct.count, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
    e.setComputePipelineState(pRead2)
    e.setBuffer(weights.buffer, offset: weights.off(p + "w2_weight"), index: 0)
    e.setBuffer(weights.buffer, offset: weights.off(p + "w2_weight_scale"), index: 1)
    e.setBuffer(distinctBuf, offset: 0, index: 2)
    e.setBuffer(out2, offset: 0, index: 3)
    e.setBytes(&args, length: MemoryLayout<ReadArgs>.size, index: 4)
    e.dispatchThreadgroups(MTLSize(width: ROW_GROUPS, height: visit.distinct.count, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
}

func encodeReal(_ e: MTLComputeCommandEncoder, _ v: Int, _ visit: Visit, width: Int) {
    let p = "layers.\(visit.layer).mlp.experts."
    let widths = [16, 8, 4, 2]
    for isW2 in [false, true] {
        let name = isW2 ? "w2" : "w13"
        let cols = isW2 ? 1152 : H
        let xOff = isW2 ? arenaOff["actq"]! : arenaOff["xq"]!
        let yOff = isW2 ? arenaOff["rows"]! : arenaOff["h13"]!
        for (i, w) in widths.enumerated() where width > w / 2 {
            let pipeline: MTLComputePipelineState
            switch w {
            case 8: pipeline = p8
            case 4: pipeline = p4
            case 2: pipeline = p2
            default: fatalError("width 16 cannot be dispatched for a check of at most 8 tokens")
            }
            e.setComputePipelineState(pipeline)
            e.setBuffer(weights.buffer, offset: weights.off(p + name + "_weight"), index: 0)
            e.setBuffer(weights.buffer, offset: weights.off(p + name + "_weight_scale"), index: 1)
            e.setBuffer(weights.buffer, offset: weights.off(p + name + "_weight_amax"), index: 2)
            e.setBuffer(weights.buffer, offset: weights.off(p + name + "_weight_outer_scale_denominator"), index: 3)
            let classSlot = (i + 3) % CLASSES
            let tileWordOffset = (v * CLASSES * TILE_SPAN + classSlot * TILE_SPAN) * TILE_WORDS
            e.setBuffer(tilesBuf, offset: tileWordOffset * 4, index: 4)
            e.setBuffer(scratch, offset: xOff, index: 5)
            e.setBuffer(scratch, offset: yOff, index: 6)
            var a = TileArgs(cols: UInt32(cols), perSlot: isW2 ? 1 : 0, stride: UInt32(stride))
            e.setBytes(&a, length: MemoryLayout<TileArgs>.size, index: 7)
            e.setBuffer(fp8, offset: 0, index: 8)
            let gridOffset = (v * CLASSES * 3 + i * 3) * 4
            e.dispatchThreadgroups(indirectBuffer: gridBuf, indirectBufferOffset: gridOffset,
                                   threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        }
        e.memoryBarrier(scope: .buffers)
    }
}

func runCheck(_ data: CheckData, readOnly: Bool) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    for v in 0..<MAX_VISITS {
        let visit = data.visits[v]
        if readOnly {
            encodeRead(e, v, visit)
        } else {
            encodeReal(e, v, visit, width: data.width)
        }
    }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1e3
    if ms <= 0 { print("invalid GPU interval \(ms)"); exit(1) }
    totalGPU += ms
    return ms
}

func validateRead(_ data: CheckData) -> (written: Int, zero: Int, nonFinite: Int) {
    let p13 = out13.contents().bindMemory(to: Float.self, capacity: MAX_VISITS * MAX_EXPERTS * ROW_GROUPS)
    let p2 = out2.contents().bindMemory(to: Float.self, capacity: MAX_VISITS * MAX_EXPERTS * ROW_GROUPS)
    var written = 0, zero = 0, nonFinite = 0
    for v in 0..<MAX_VISITS {
        for e in data.visits[v].distinct {
            let base = (v * MAX_EXPERTS + Int(e)) * ROW_GROUPS
            for g in 0..<ROW_GROUPS {
                for p in [p13, p2] {
                    let x = p[base + g]
                    written += 1
                    if !x.isFinite { nonFinite += 1 }
                    if x == 0 { zero += 1 }
                }
            }
        }
    }
    return (written, zero, nonFinite)
}

func validateReal(_ data: CheckData) -> (written: Int, zero: Int, nonFinite: Int) {
    let p = scratch.contents().bindMemory(to: Float.self, capacity: 8 * stride)
    var written = 0, zero = 0, nonFinite = 0
    let rowsOff = arenaOff["rows"]! / 4
    for t in 0..<data.width {
        let base = rowsOff + t * stride
        for i in 0..<(8 * H) {
            let x = p[base + i]
            written += 1
            if !x.isFinite { nonFinite += 1 }
            if x == 0 { zero += 1 }
        }
    }
    return (written, zero, nonFinite)
}

func median(_ xs: [Double]) -> Double {
    let s = xs.sorted(); let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}

let routes8 = loadRoutes(routes8Path, width: 8)
let routes4 = loadRoutes(routes4Path, width: 4)
for (width, routes) in [(8, routes8), (4, routes4)] {
    // The job buffers are shared, so fill them right before their own runs.
    let data = makeCheck(width: width, routes: routes)
    memset(out13.contents(), 0, out13.length)
    memset(out2.contents(), 0, out2.length)
    var readTimes: [Double] = [], realTimes: [Double] = []
    for round in 0..<rounds {
        let warmMs = warmOnce(reps: warmReps)
        if warmMs > 50.0 { print("GPU_LIMIT_EXCEEDED warm \(warmMs)"); exit(1) }
        let order = round % 2 == 0 ? [true, false] : [false, true]
        for ro in order {
            let ms = runCheck(data, readOnly: ro)
            if ro { readTimes.append(ms) } else { realTimes.append(ms) }
            print(String(format: "RUN width=%d round=%d arm=%@ gpu_ms=%.3f warm_ms=%.2f",
                         data.width, round, ro ? "read" : "real", ms, warmMs))
        }
    }
    let rms = median(readTimes), realms = median(realTimes)
    let readGB = Double(data.distinctTotal) * Double(EXPERT_BYTES) / 1e9
    let realGB = Double(data.tilesTotal) * Double(EXPERT_BYTES) / 1e9
    let rv = validateRead(data)
    let kv = validateReal(data)
    print(String(format: "READ_CHECK width=%d written=%d zero=%d nonFinite=%d", data.width, rv.written, rv.zero, rv.nonFinite))
    print(String(format: "REAL_CHECK width=%d written=%d zero=%d nonFinite=%d", data.width, kv.written, kv.zero, kv.nonFinite))
    print(String(format: "WIDTH %d visits=%d distinct_total=%d distinct_mean=%.2f tiles_total=%d tiles_mean=%.2f read_ms=%.3f read_GB=%.3f read_GBs=%.1f real_ms=%.3f real_GB=%.3f real_GBs=%.1f",
                 data.width, MAX_VISITS, data.distinctTotal, Double(data.distinctTotal) / Double(MAX_VISITS),
                 data.tilesTotal, Double(data.tilesTotal) / Double(MAX_VISITS),
                 rms, readGB, readGB / (rms / 1000.0),
                 realms, realGB, realGB / (realms / 1000.0)))
    if data.width == 8 && rms > 12.5 { print("KILL_READ_OVER_12_5_MS") }
    if rv.nonFinite > 0 || rv.zero > 0 {
        print("READ_VALIDATION_FAILED width=\(data.width) zero=\(rv.zero) nonFinite=\(rv.nonFinite)"); exit(1)
    }
    if kv.nonFinite > 0 || kv.zero > 0 {
        print("REAL_VALIDATION_FAILED width=\(data.width) zero=\(kv.zero) nonFinite=\(kv.nonFinite)"); exit(1)
    }
}
print(String(format: "TOTAL_GPU_MS %.1f budget_ms=%.0f warm_reps=%d rounds=%d", totalGPU, GPU_BUDGET_MS, warmReps, rounds))
if totalGPU > GPU_BUDGET_MS { print("GPU_BUDGET_EXCEEDED"); exit(1) }
