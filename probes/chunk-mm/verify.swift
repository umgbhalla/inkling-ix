// Test the engine's actual kernels against the sum order in README.md.
// Build with swiftc -O -j 2 verify.swift -o /tmp/verify
// Run from the repo root with probes/harness/ixprobe chunk-verify --lease gpu -- /tmp/verify engine/build/ix.metallib
import Foundation
import Metal

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}
guard CommandLine.arguments.count == 2 else { fail("usage: verify PATH/ix.metallib") }
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let lib = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let thin = lib.functionNames.contains("expert_nvfp4_16")
guard lib.functionNames.contains("gemm_32"), thin || lib.functionNames.contains("expert_nvfp4_wide") else {
    fail("This library predates the interleaved chains. Rebuild the engine first.")
}
func buffer<T>(_ values: [T]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
func args(_ values: Int...) -> MTLBuffer { buffer(values.map { UInt32($0) }) }
func output(_ count: Int) -> MTLBuffer { buffer(Array(repeating: UInt32.max, count: count)) }
func run(_ name: String, _ buffers: [MTLBuffer], _ width: Int, _ height: Int = 1, threads: Int = 32) throws {
    guard let kernel = lib.makeFunction(name: name) else { fail("missing kernel \(name)") }
    let pipe = try device.makeComputePipelineState(function: kernel)
    let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.dispatchThreadgroups(MTLSize(width: width, height: height, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
}

var errors = 0, checked = 0, guards = 0
func check(_ name: String, _ got: MTLBuffer, _ expected: [UInt32]) {
    precondition(got.length == expected.count * 4)
    let words = got.contents().assumingMemoryBound(to: UInt32.self)
    var missed = 0
    for (i, want) in expected.enumerated() where words[i] != want {
        if missed == 0 {
            print("\(name)[\(i)] [M] got 0x\(String(words[i], radix: 16)), expected 0x\(String(want, radix: 16)) [S]")
        }
        missed += 1
    }
    errors += missed
    let padding = expected.lazy.filter { $0 == .max }.count
    checked += expected.count - padding
    guards += padding
}
let H = 2304

// Columns 0 and 1 add before 64 in the new order. In the old order 0 and 64 cancel first.
// The first logit changes from 2^-24 to zero. The other logit is exactly between them.
func head() throws {
    var w = [UInt16](repeating: 0, count: 2 * H)
    w[0] = 0x3f80
    w[1] = 0x3380
    w[64] = 0xbf80
    w[H] = 0x3300
    let weights = buffer(w), x = buffer([Float](repeating: 1, count: H))
    let full = output(2), part = output(2), token = output(1), log = output(1)
    let expected: [UInt32] = [0, Float(0x1p-25).bitPattern]
    try run("gemv", [weights, x, full, args(H, 0)], 1)
    try run("argmax_part", [full, part, args(2)], 1)
    try run("argmax_final", [part, token, log, args(1, 0)], 1, threads: 1)
    check("gemv", full, expected)
    check("full pick", token, [1])
    check("full log", log, [1])
    let ids = args(1, 0)
    for fallback in [false, true] {
        let cand = output(2), logits = output(2), pick = output(1), generated = output(1)
        let ctrl = args(2, 0, 0, fallback ? 1 : 0, 0)
        if fallback {
            try run("head_full_fallback", [weights, x, logits, ctrl, args(H, 2)], 2)
            check("fallback", logits, expected)
        } else {
            try run("head_gather", [weights, x, ids, ctrl, cand, args(H)], 2)
            check("gather", cand, expected.reversed())
        }
        try run("head_pick", [cand, ids, logits, ctrl, pick, generated, args(2, 2)], 1, threads: 256)
        let path = fallback ? "fallback" : "gather"
        check("\(path) pick", pick, [1])
        check("\(path) log", generated, [1])
    }
}

// The compact count also drives the indirect gather dispatch. Trigger an
// overflow with valid decoy storage past the cap, so a regression fails by
// writing the sentinel, without making the test access unallocated memory.
func headGuards() throws {
    let x = buffer([Float](repeating: 1, count: H))
    var w = [UInt16](repeating: 0, count: 4 * H)
    for (i, value) in [1, 2, 2, -1].enumerated() { w[i * H] = UInt16(Float(value).bitPattern >> 16) }
    let weights = buffer(w), expected = [Float(1), 2, 2, -1].map { $0.bitPattern }
    let ids = args(2, 1, 0, 0), cand = output(4), logits = output(4), token = output(1), log = output(1)
    let normal = args(3, 1, 1, 0, 0)
    try run("head_gather", [weights, x, ids, normal, cand, args(H)], 3)
    check("odd gather", cand, [expected[2], expected[1], expected[0], .max])
    try run("head_full_fallback", [weights, x, logits, normal, args(H, 3)], 4)
    check("unused fallback", logits, Array(repeating: .max, count: 4))
    try run("head_pick", [cand, ids, logits, normal, token, log, args(4, 3)], 1, threads: 256)
    check("tie", token, [1])
    let ctrl = args(0, 1, 1, 0, 0), launch = args(0, 1, 1)
    let zero = args(0, 0, 0, 0), untouched = output(4)
    try run("head_compact", [zero, zero, ids, ctrl, zero, launch, args(4, 2, 1)], 1, threads: 256)
    check("overflow flag", ctrl, [4, 1, 1, 1, 0])
    check("fallback grid", launch, [4, 1, 1])
    try run("head_gather", [weights, x, ids, ctrl, untouched, args(H)], 4)
    check("skipped overflow gather", untouched, Array(repeating: .max, count: 4))
    try run("head_full_fallback", [weights, x, logits, ctrl, args(H, 2)], 4)
    check("overflow fallback", logits, expected)
    let norm = output(1)
    for value: Float in [0, 0x1p-70, .infinity, .nan] {
        var small = [Float](repeating: 0, count: H)
        small[H - 1] = value
        let bad = args(0, 1, 1, 0, 0), grid = args(0, 1, 1)
        try run("head_hnorm", [buffer(small), norm, bad], 1, threads: 256)
        check("unsafe norm", bad, [0, 1, 1, 0, 1])
        try run("head_compact", [zero, zero, ids, bad, zero, grid, args(4, 2, 1)], 1, threads: 256)
        check("unsafe norm fallback grid", grid, [4, 1, 1])
    }
    // No quantization error. The radius must still cover the additive flush term.
    let low = output(1), high = output(1), nb = H / 32
    let codes = buffer([UInt8](repeating: 0, count: nb * 20))
    let scales = buffer([UInt16](repeating: 0, count: nb))
    try run("head_hnorm", [x, norm, ctrl], 1, threads: 256)
    check("finite norm", ctrl, [4, 1, 1, 1, 0])
    try run("head_screen5f", [codes, scales, zero, x, norm, low, high, args(1, nb)], 1)
    let lo = low.contents().load(as: Float.self), hi = high.contents().load(as: Float.self)
    if !lo.isFinite || !hi.isFinite || lo > -8.2e-35 || hi < 8.2e-35 {
        print("missing absolute screen margin [M]", lo, hi)
        errors += 1
    }
    checked += 2
}

// Check selection across the last complete tile, its scalar tail, and
// the boundary between two partial maxima. Both output paths break ties
// by the lower row id. An earlier token must not be overwritten.
func fullHeadPicks() throws {
    let rows = 200058, tail = rows / 16 * 16, groups = (rows + 1023) / 1024
    for tied in [[rows - 1], [tail, tail - 1], [rows - 1, 1024, 1023], [31, 32], [32, 0]] {
        var scores = [Float](repeating: -1, count: rows)
        for i in tied { scores[i] = 1 }
        let logits = buffer(scores), best = output(groups * 2)
        let token = output(1), log = output(4), want = UInt32(tied.min()!)
        try run("argmax_part", [logits, best, args(rows)], groups)
        try run("argmax_final", [best, token, log, args(groups, 2)], 1, threads: 1)
        check("full head tie", token, [want])
        check("full head destination", log, [.max, .max, want, .max])

        let fallback = output(1)
        try run("head_pick", [args(0), args(0), logits, args(0, 1, 1, 1, 0),
                              fallback, output(1), args(rows, 1)], 1, threads: 256)
        check("fallback tie", fallback, [want])
    }
}

// Compare every endpoint to an independent single-head launch. A padded
// token pitch catches indexing by H. Infinite norm forces unbounded intervals.
func batchedScreen() throws {
    let rows = 11, nb = H / 32, pitch = H + 64, count = 8
    let codes = buffer((0..<(rows * nb * 20)).map { UInt8(truncatingIfNeeded: 73 * $0 + 19) })
    let scales = buffer((0..<(rows * nb)).map { Float16(Float($0 % 23 + 1) / 512).bitPattern })
    let errors = buffer((1...rows).map { Float($0) / 8192 })
    var x = [Float](repeating: .nan, count: pitch * count)
    let norms: [Float] = [1, .infinity, 3, 5, 11, 17, 19, 23]
    var lows = [UInt32](), highs = [UInt32]()
    for t in 0..<count {
        for j in 0..<H { x[t * pitch + j] = Float((j * (t + 7) + 31) % 157 - 78) / 37 }
        let input = buffer(Array(x[(t * pitch)..<(t * pitch + H)]))
        let lo = output(rows), hi = output(rows)
        try run("head_screen5f", [codes, scales, errors, input, buffer([norms[t]]), lo, hi, args(rows, nb)], rows)
        lows += UnsafeBufferPointer(start: lo.contents().assumingMemoryBound(to: UInt32.self), count: rows)
        highs += UnsafeBufferPointer(start: hi.contents().assumingMemoryBound(to: UInt32.self), count: rows)
    }
    for n in [2, 3, 4, 8] {
        let lo = output(rows * count + 1), hi = output(rows * count + 1)
        let guardWords = [UInt32](repeating: .max, count: rows * (count - n) + 1)
        try run("head_screen_x\(n)", [codes, scales, errors, buffer(x), buffer(norms), lo, hi, args(rows, nb, pitch)], rows)
        check("batch \(n) lower", lo, Array(lows.prefix(n * rows)) + guardWords)
        check("batch \(n) upper", hi, Array(highs.prefix(n * rows)) + guardWords)
    }
}

// One reference for both the scalar and matrix kernels. Each chain keeps its
// accumulator across blocks. The final additions are separate, in chain order.
func dot(_ w: [Float], row: Int, _ x: [Float], offset: Int, cols: Int, block: Int, parts: Int) -> Float {
    var total: Float = 0
    for p in 0..<parts {
        var part: Float = 0
        for b in stride(from: p * block, to: cols, by: parts * block) {
            for c in b..<(b + block) { part.addProduct(x[offset + c], w[row * cols + c]) }
        }
        total += part
    }
    return total
}
func rounded(_ value: Float) -> UInt32 {
    let hi = value.bitPattern >> 16, lo = value.bitPattern & 0xffff
    let up = lo > 0x8000 || (lo == 0x8000 && hi & 1 == 1)
    return (up ? hi + 1 : hi) << 16
}
var seed: UInt64 = 11
func bits() -> UInt32 {
    seed = seed &* 6364136223846793005 &+ 1442695040888963407
    return UInt32(seed >> 32)
}
func sample() -> Float {
    let b = bits()
    return Float(bitPattern: (b & 0x807fffff) | ((120 + (b >> 23) % 8) << 23))
}

func dense(cols: Int, rows: Int) throws {
    let pitch = cols + 16, tile = rows % 32 == 0 ? 32 : 8
    var x = (0..<(16 * pitch)).map { _ in sample() }
    var w = (0..<(rows * cols)).map { _ in Float(bitPattern: sample().bitPattern & 0xffff0000) }
    for i in 0..<(6 * cols) { w[i] = 0 }
    // A split product loses the residual. Test both an instruction boundary
    // and the carry into the next non-adjacent block of the same chain.
    for (r, a, b) in [(0, 7, 8), (1, 15, 256)] {
        x[a] = -0x1.020002p0
        x[b] = 0x1.000002p0
        w[r * cols + a] = 1
        w[r * cols + b] = 0x1.02p0
    }
    // Distinguish a left fold from a tree inside a chain and between chains.
    let terms: [Float] = [1, 0x1p-25, -1, 0x1p-25]
    for i in terms.indices {
        x[16 * i] = 1
        x[2 + i] = 1
        w[2 * cols + 16 * i] = terms[i]
        w[3 * cols + 2 + i] = terms[i]
    }
    // Ties on either side of an odd BF16 mantissa.
    x[1] = 1
    w[4 * cols] = 1
    w[4 * cols + 1] = 0x1p-8
    w[5 * cols] = 1
    w[5 * cols + 1] = 0x1.8p-7
    let weights = buffer(w.map { UInt16($0.bitPattern >> 16) }), input = buffer(x)
    let sums = (0..<(16 * rows)).map { i in
        dot(w, row: i % rows, x, offset: i / rows * pitch, cols: cols, block: 16, parts: 16)
    }
    precondition(Array(sums.prefix(4)) == [0x1p-30, 0x1p-30, 0x1p-25, 0x1p-25])
    for round in [0, 1] {
        let single = output(rows), chunk = output(16 * pitch)
        try run("gemv", [weights, input, single, args(cols, round)], rows / 2)
        try run("gemm_\(tile)", [weights, input, chunk, args(cols, round, pitch, 16)], rows / tile)
        let want = sums.map { round == 1 ? rounded($0) : $0.bitPattern }
        check("gemv cols=\(cols) round=\(round)", single, Array(want.prefix(rows)))
        var slab = [UInt32](repeating: .max, count: 16 * pitch)
        for i in want.indices { slab[i / rows * pitch + i % rows] = want[i] }
        check("gemm_\(tile) cols=\(cols) round=\(round)", chunk, slab)
        for width in [8, 32] where rows % width == 0 {
            let name = "gemm_prompt\(width)"
            if !lib.functionNames.contains(name) { continue }
            let two = buffer(x + x.reversed()), reference = output(32 * pitch)
            try run("gemm_\(tile)", [weights, two, reference, args(cols, round, pitch, 17)], rows / tile, 2)
            let words = reference.contents().assumingMemoryBound(to: UInt32.self)
            let both = Array(UnsafeBufferPointer(start: words, count: 32 * pitch))
            for count in [9, 16, 17, 31, 32] {
                let tiles = (count + 15) / 16
                let prompt = output(tiles * 16 * pitch)
                try run(name, [weights, two, prompt, args(cols, round, pitch, count)], rows / width, tiles, threads: 512)
                let expected = tiles == 1 ? slab : both
                check("\(name) cols=\(cols) tokens=\(count) round=\(round)", prompt, expected)
            }
        }
        if thin {
            for count in 2...8 {
                let kernel = count <= 4 ? "gemm_thin4" : "gemm_thin8"
                let result = output(16 * pitch)
                try run(kernel, [weights, input, result, args(cols, round, pitch, count)], rows / 2)
                let unused = Array(repeating: UInt32.max, count: (16 - count) * pitch)
                let expected = Array(slab.prefix(count * pitch)) + unused
                check("\(kernel) tokens=\(count)", result, expected)
                if rows % 16 == 0 && lib.functionNames.contains("gemm_step") {
                    let step = output(16 * pitch)
                    try run("gemm_step", [weights, input, step, args(cols, round, pitch, count)], rows / 16, threads: 512)
                    check("gemm_step cols=\(cols) tokens=\(count)", step, expected)
                }
            }
        }
    }
}

// The two expert formats use the same dot order but different scales and codes.
// Cover a shared input and per-slot inputs at the two real reduction widths.
func experts(nv: Bool, cols: Int) throws {
    let name = nv ? "expert_nvfp4" : "expert_mxfp8"
    let rows = 32, pitch = 8 * H + 32, perSlot = cols == H ? 0 : 1
    let levels: [Float] = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    let fp8: [Float] = (0..<256).map { b in
        let e = (b >> 3) & 15, m = Float(b & 7)
        let v = e == 0 ? m * 0x1p-9 : (8 + m) * Float(sign: .plus, exponent: e - 10, significand: 1)
        return b & 128 == 0 ? v : -v
    }
    var codes = (0..<(rows * cols / (nv ? 2 : 1))).map { _ in UInt8(truncatingIfNeeded: bits()) }
    var scales = (0..<(rows * cols / (nv ? 16 : 32))).map { _ in
        nv ? UInt8(32 + bits() % 64) : UInt8(120 + bits() % 8)
    }
    // Make the first row constant. Its first input distinguishes 8-column
    // from 16-column expert blocks, even after rounding to BF16.
    for i in 0..<(codes.count / rows) { codes[i] = nv ? 0x22 : 0x38 }
    for i in 0..<(scales.count / rows) { scales[i] = nv ? 0x38 : 127 }
    var x = (0..<(pitch * 16)).map { _ in sample() }
    for i in 0..<cols { x[i] = 0 }
    x[0] = 1
    x[8] = 0x1p-25
    x[64] = -1
    let amax: Float = 3, denom: Float = 2
    var w = [Float](repeating: 0, count: rows * cols)
    for i in w.indices {
        if nv {
            let nibble = Int(codes[i / 2] >> ((i % 2) * 4)) & 15
            let level = nibble < 8 ? levels[nibble] : -levels[nibble - 8]
            w[i] = level * (fp8[Int(scales[i / 16])] * (amax / denom))
        } else {
            w[i] = fp8[Int(codes[i])] * Float(bitPattern: UInt32(scales[i / 32]) << 23)
        }
    }
    let weights = [buffer(codes), buffer(scales), buffer([amax]), buffer([denom])]
    let input = buffer(x), table = buffer(fp8)
    let single = output(rows)
    try run(name, weights + [args(0), input, single, args(cols, perSlot), table], rows / 4)
    let items = (0..<16).map { $0 * 8 + $0 % 8 }
    let want: [[UInt32]] = items.map { item in
        let off = item / 8 * pitch + perSlot * (item % 8) * cols
        return (0..<rows).map { row in
            rounded(dot(w, row: row, x, offset: off, cols: cols, block: nv ? 8 : 16, parts: 8))
        }
    }
    precondition(want[0][0] == (nv ? Float(0x1.8p-25) : Float(0)).bitPattern)
    check(name, single, want[0])
    for count in thin ? [1, 2, 3, 4, 5, 7, 8, 9, 15, 16] : [7, 15, 16] {
        let width = [2, 4, 8, 16].first { $0 >= count }!
        let suffix = thin ? String(width) : (count <= 8 ? "narrow" : "wide")
        let kernel = name + "_" + suffix
        let active = Array(items.prefix(count).reversed())
        let tile = [0, count] + active + Array(repeating: active.last!, count: 16 - count)
        let chunk = output(16 * pitch)
        try run(kernel, weights + [buffer(tile.map { UInt32($0) }), input, chunk, args(cols, perSlot, pitch), table], rows / (width < 8 ? 4 : 16))
        var slab = [UInt32](repeating: .max, count: 16 * pitch)
        for item in active {
            let t = item / 8, base = t * pitch + item % 8 * H
            for r in 0..<rows { slab[base + r] = want[t][r] }
        }
        check("\(kernel) cols=\(cols) users=\(count)", chunk, slab)
    }
}

try head()
try headGuards()
try fullHeadPicks()
if lib.functionNames.contains("head_screen_x2") { try batchedScreen() }
try dense(cols: H, rows: 24)
try dense(cols: H, rows: 32)
try dense(cols: 3072, rows: 32)
try dense(cols: 4608, rows: 64)
for nv in [true, false] {
    try experts(nv: nv, cols: H)
    try experts(nv: nv, cols: H / 2)
}
print("\(errors) mismatches in \(checked) results and \(guards) padding words [M]")
if errors > 0 { exit(1) }
