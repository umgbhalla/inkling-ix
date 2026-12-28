// Check the actual planners, plan_experts and plan_rowpair, before letting an indirect dispatch consume its output.
// Run under ixprobe with the engine library built from the same revision.
import Foundation
import Metal

func fail(_ message: String) -> Never {
    FileHandle.standardError.write(Data((message + "\n").utf8))
    exit(1)
}
guard CommandLine.arguments.count == 2 else { fail("usage: plan PATH/ix.metallib") }
let device = MTLCreateSystemDefaultDevice()!, queue = device.makeCommandQueue()!
let lib = try device.makeLibrary(URL: URL(fileURLWithPath: CommandLine.arguments[1]))
let planners = try ["plan_experts", "plan_rowpair"].map { name in
    guard let kernel = lib.makeFunction(name: name) else { fail("missing \(name)") }
    return (name: name, pipe: try device.makeComputePipelineState(function: kernel))
}
guard lib.functionNames.contains("expert_nvfp4_16") && lib.functionNames.contains("expert_nvfp4_2") else {
    fail("This library predates the four expert widths.")
}

let experts = 128, slots = 8, words = 18, pitch = 32, limit = 512
let widths = [16, 8, 4, 2]
// Same layout as Engine. Only the widest class can have multiple records per expert.
let starts = [3 * experts, 0, experts, 2 * experts]
let maxWide = (slots * limit + 7 * experts) / 16
let reserved = 3 * experts + maxWide
func buffer(_ values: [UInt32]) -> MTLBuffer {
    values.withUnsafeBytes { device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)! }
}
func groups(_ counts: [Int]) -> [[Int]] {
    counts.enumerated().flatMap { g, count in
        Array(repeating: (0..<slots).map { g * slots + $0 }, count: count)
    }
}
func shuffled(_ count: Int) -> [[Int]] {
    (0..<count).map { t in
        let first = (11 * t + t * t % 23) % experts
        return (0..<slots).map { (first + $0 * 13) % experts }
    }
}

// The CPU groups item ids by expert, then cuts each list and pads the last
// record by repeating its final user. Compare payloads as well as grid counts.
var bad = 0, checked = 0, peak = 0
func check(_ name: String, _ tokens: [[Int]]) throws {
    for planner in planners { try check(name, tokens, planner.pipe, pair: planner.name == "plan_rowpair") }
}
func check(_ name: String, _ tokens: [[Int]], _ pipe: MTLComputePipelineState, pair: Bool) throws {
    var ids = [UInt32](repeating: .max, count: tokens.count * pitch)
    var lists = [[UInt32]](repeating: [], count: experts)
    for (t, row) in tokens.enumerated() {
        precondition(row.count == slots && Set(row).count == slots)
        for (slot, expert) in row.enumerated() {
            ids[t * pitch + slot] = UInt32(expert)
            lists[expert].append(UInt32(t * slots + slot))
        }
    }
    var plan = [[[UInt32]]](repeating: [], count: widths.count)
    for (expert, items) in lists.enumerated() {
        // plan_experts cuts 5 to 8 users into 4 and the rest in steps of at most 8 tokens.
        let most = !pair && tokens.count <= 8 && items.count > 4 ? 4 : 16
        for start in stride(from: 0, to: items.count, by: most) {
            let users = Array(items[start..<min(start + most, items.count)])
            let c = widths.lastIndex(where: { $0 >= users.count })!
            let pad = Array(repeating: users.last!, count: 16 - users.count)
            plan[c].append([UInt32(expert), UInt32(users.count)] + users + pad)
        }
    }
    // Extra sentinel space lets a mismatched host and library report a failure safely.
    let tiles = buffer(Array(repeating: .max, count: words * 4 * 256))
    let grid = buffer(Array(repeating: .max, count: 12)), pairGrid = buffer(Array(repeating: .max, count: 12))
    let cb = queue.makeCommandBuffer()!, enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    let args = buffer([UInt32(tokens.count), UInt32(pitch)])
    for (i, b) in ([buffer(ids), tiles, grid] + (pair ? [pairGrid] : []) + [args]).enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: experts, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
    let header = grid.contents().assumingMemoryBound(to: UInt32.self)
    let pairHeader = pairGrid.contents().assumingMemoryBound(to: UInt32.self)
    let records = tiles.contents().assumingMemoryBound(to: UInt32.self)
    var wrong = 0
    var used = Set<Int>()
    for (c, group) in plan.enumerated() {
        if tokens.count <= widths[c] / 2 && header[3 * c + 1] != 0 {
            fail("Engine would skip a nonempty expert grid for \(name).")
        }
        let shape = [2304 / (widths[c] >= 8 ? 16 : 8), group.count, 1]
        for i in 0..<3 where header[3 * c + i] != shape[i] { wrong += 1 }
        let pairShape = [2304 / (widths[c] >= 8 ? 32 : 8), group.count, 1]
        for i in 0..<3 where pair && pairHeader[3 * c + i] != pairShape[i] { wrong += 1 }
        for (j, tile) in group.enumerated() {
            let index = starts[c] + j
            guard index < reserved, used.insert(index).inserted else {
                fail("Reference plan exceeded its reserved region.")
            }
            let first = index * words
            if tile.indices.contains(where: { tile[$0] != records[first + $0] }) { wrong += 1 }
        }
        precondition(group.count <= (c == 0 ? maxWide : experts))
    }
    for index in 0..<(tiles.length / (4 * words)) where !used.contains(index) {
        if (0..<words).contains(where: { records[index * words + $0] != .max }) { wrong += 1 }
    }
    if wrong > 0 || name == "collision" || name == "maximum" {
        print("\(name)\(pair ? ", rowpair" : "") GPU counts [M]", widths.indices.map { header[3 * $0 + 1] },
              "wrong records or dimensions [M]", wrong)
    }
    peak = max(peak, plan[0].count)
    checked += tokens.count * slots
    bad += wrong
}

try check("collision", groups([25, 25, 9, 5] + Array(repeating: 16, count: 12)))
try check("maximum", groups(Array(repeating: 41, count: 7) + Array(repeating: 25, count: 9)))
try check("tails", groups(Array(1...16)))
try check("concentrated", groups([limit]))
// All tokens pick the same experts. This maximizes the width of each
// selected tile and exercises both sides of every host dispatch cutoff.
for n in 2...9 { try check("shared-\(n)", groups([n])) }
// Rotate the slot of each expert at the edges of the SIMD groups.
// This also fills the highest bits of the last packed word.
let edges = [0, 31, 32, 63, 64, 95, 96, 127]
let rotated = (0..<limit).map { t in (0..<slots).map { edges[(t + $0) % slots] } }
try check("rotated", rotated)
for n in 2...limit {
    try check("shuffle-\(n)", shuffled(n))
}
print("\(checked) routed items, peak \(peak) wide records, \(bad) failures [M]")
if bad != 0 || peak != maxWide { exit(1) }
