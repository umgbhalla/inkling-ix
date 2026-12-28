import Foundation
import Metal

func fail(_ message: String) -> Never { print(message); exit(1) }

let args = CommandLine.arguments
guard args.count == 4 else { fail("usage: bench MODEL LIB IDS") }
var ids = try String(contentsOfFile: args[3], encoding: .utf8).split(whereSeparator: \.isWhitespace).map { Int($0)! }
guard ids.count == 10000 else { fail("expected 10000 prompt IDs") }
guard ProcessInfo.processInfo.environment["IX_EXACT"] != "1" else { fail("expected matrix prompt") }
#if LIFT
let n = 512
let tail = try String(contentsOfFile: "engine/tests/data/prompt.ids", encoding: .utf8)
ids += tail.split(whereSeparator: \.isWhitespace).prefix(240).map { Int($0)! }
guard ids.count == 10240 else { fail("short last chunk") }
#else
let n = 256
#endif
let focus = ProcessInfo.processInfo.environment["WIDE_SCALE_POS"]
guard focus == nil || focus == "0" || focus == "9728" else { fail("bad focus position") }
let target = Int(focus ?? "9728")!
let engine = Engine(model: args[1], library: args[2], cap: 11000, chunk: n, sampling: nil)
guard engine.chunk == n else { fail("wrong chunk size") }
#if LIFT
guard focus != nil, engine.supports("lift") else { fail("missing position or lift pipelines") }
let choices = ["lift"]
#elseif JOIN
guard focus != nil else { fail("set WIDE_SCALE_POS") }
let choices = ["join"].filter { engine.supports($0) }
#elseif NEXT
guard focus != nil else { fail("set WIDE_SCALE_POS") }
let choices = ["nv8", "mx16"].filter { engine.supports($0) }
#else
let choices = (focus == nil ? ["scale", "rows", "users"] : ["scale"]).filter { engine.supports($0) }
#endif
guard !choices.isEmpty else { fail("no supported pipeline") }
var burst = 0.0, maxBurst = 0.0

func rest() {
    Thread.sleep(forTimeInterval: focus == nil ? 3 : 6)
    burst = 0
}

func step(_ pos: Int, _ tag: String, count: Int = n) -> Double {
    if burst >= 0.85 { rest() }
    engine.lab = tag
    engine.labCalls = 0
    let cb = engine.step(pos: pos, prompt: ids[pos..<pos+count], heads: 0, reading: true)
    let expected = ["stock": 0, "mx16": 8, "join": 48, "lift": 176][tag] ?? 88
    guard engine.labCalls == expected else { fail("inactive \(tag) \(engine.labCalls)") }
    cb.commit()
    cb.waitUntilCompleted()
    if let e = cb.error { fail("GPU error \(e)") }
    let dt = cb.gpuEndTime - cb.gpuStartTime
    burst += dt
    maxBurst = max(maxBurst, burst)
    guard dt > 0 && burst < 2 else { fail("GPU burst guard") }
    return dt * 1000
}

func profile(_ pos: Int) {
    let plans = engine.device.makeBuffer(length: 48 * 65536, options: .storageModeShared)!
    engine.capture = plans
    _ = step(pos, "stock")
    engine.capture = nil
    var counts = [Int: Int]()
    var wide = 0, used = 0, joined = 0, active = 0, emitted = 0, wideExperts = 0
    for (v, layer) in VisitPlan.layers.enumerated() where layer < 20 {
        let p = plans.contents().advanced(by: v * 65536).assumingMemoryBound(to: UInt32.self)
        var users = [Int](repeating: 0, count: 128), picks = Set<UInt32>()
        for (c, width) in [16, 8, 4, 2].enumerated() {
            let tiles = Int(p[c*3+1])
            guard tiles <= (c == 0 ? (n*8 + 128*7)/16 : 128) else { fail("bad grid") }
            emitted += tiles
            for j in 0..<tiles {
                let offset = 64 + ((c+3)%4*128 + j)*18
                let expert = Int(p[offset]), count = Int(p[offset+1])
                guard expert < 128 && count > width/2 - (width == 2 ? 1 : 0) && count <= width else { fail("bad tile") }
                users[expert] += count
                if c == 0 { wide += 1; used += count }
                for i in 0..<count {
                    let pick = p[offset+2+i]
                    guard pick < n*8 && picks.insert(pick).inserted else { fail("bad pick") }
                }
            }
        }
        guard picks.count == n*8 else { fail("incomplete routes") }
        for u in users {
            counts[u, default: 0] += 1
            if u > 0 { active += 1 }
            let tiles = u/16 + (u%16 > 8 ? 1 : 0)
            if tiles > 0 { wideExperts += 1 }
            joined += tiles/2
        }
    }
    print("ROUTES \(pos) tiles=\(emitted) active=\(active) wide=\(wide) wide_experts=\(wideExperts) wide_users=\(used) joins=\(joined)")
    print("HIST \(pos) " + counts.keys.sorted().map { "\($0)=\(counts[$0]!)" }.joined(separator: " "))
}

// Only the new KV rows and convolution history can change. This chunk
// is aligned and does not straddle the end of the local ring.
let regions: [(UnsafeMutableRawPointer, Int)] = {
    var parts = [(engine.history.contents(), engine.history.length)]
    for v in VisitPlan.layers.indices {
        let offset = engine.kv.offset(visit: v, pos: target)
        let end = engine.kv.offset(visit: v, pos: target+n-1)
        precondition(end - offset == (n-1)*KVLayout.rowBytes)
        for b in [engine.keys, engine.values] { parts.append((b.contents()+offset, n*KVLayout.rowBytes)) }
    }
    return parts
}()

func matches(_ saved: [Data], _ finalRows: [Data]) -> Bool {
    for (i, part) in regions.enumerated() {
        if !saved[i].withUnsafeBytes({ memcmp($0.baseAddress!, part.0, part.1) == 0 }) { return false }
    }
    for i in 0..<n {
        if !finalRows[i].withUnsafeBytes({ memcmp($0.baseAddress!, engine.labResidual(i), H*4) == 0 }) { return false }
    }
    return true
}

for pos in stride(from: 0, to: target, by: n) {
    autoreleasepool {
        if pos == 0 || pos == 4608 { profile(pos) }
        else { _ = step(pos, "stock") }
    }
}
let initial = regions.map { Data(bytes: $0.0, count: $0.1) }
profile(target)
let reference = regions.map { Data(bytes: $0.0, count: $0.1) }
let finalRows = (0..<n).map { Data(bytes: engine.labResidual($0), count: H*4) }

func restore() {
    for (i, part) in regions.enumerated() {
        initial[i].copyBytes(to: part.0.assumingMemoryBound(to: UInt8.self), count: part.1)
    }
}

func replay(_ tag: String) -> Double {
    autoreleasepool {
        restore()
        let ms = step(target, tag)
        guard matches(reference, finalRows) else { fail("DIFFERENT \(tag) at \(target)") }
        return ms
    }
}

// A rested first step pays clock ramp regardless of the variant.
// Put that cost on an unscored stock step before each pair.
if focus == nil {
    _ = replay("stock")
    for tag in choices { _ = replay(tag) }
}
for i in 0..<4 {
    for tag in i % 2 == 0 ? choices : Array(choices.reversed()) {
        rest()
        #if LIFT
        // Two full chunks need most of the burst budget. Warm with a shorter stock step.
        restore()
        let warm = step(target, "stock", count: 64)
        #else
        let warm = replay("stock")
        #endif
        guard burst < 0.55 else { fail("warmup too slow for a pair") }
        let ab = i == 0 || i == 3
        let x = replay(ab ? "stock" : tag)
        guard burst < 0.85 else { fail("would rest inside pair") }
        let y = replay(ab ? tag : "stock")
        print("WARM \(tag) \(warm)")
        let (a,b) = ab ? (x,y) : (y,x)
        print("PAIR \(tag) \(ab ? "AB" : "BA") \(a) \(b) \(a-b) same_bits=1")
    }
}
print("[M] max_burst_s=\(maxBurst)")
