// Compile with Engine.swift, Profile.swift and Weights.swift. This check does not load a model.
@main
struct CheckKVLayout {
    static func main() {
        let ring = 1024 + KVLayout.chunk
        precondition(KVLayout.window == 1024 && KVLayout.chunk == 512 && KVLayout.ring == 1536 && ring == 1536)
        // 512 needs 1.366 GB at cap 11,000; smaller memory falls back to a smaller padded chunk.
        let arena = 2_668_544, budget = 2_147_483_648
        precondition(Engine.fittingChunk(512, arena: arena, budget: budget) == 512)
        precondition(Engine.fittingChunk(512, arena: arena, budget: 1_073_741_824) == 400)
        precondition(Engine.fittingChunk(29, arena: 1 << 20, budget: 24 << 20) == 16)
        precondition(Engine.fittingChunk(29, arena: 2 << 20, budget: 24 << 20) == 1)
        let cases = [1, 64, 1023, 1024, 1025, 1055, 1056, 1057, 1151, 1152, 1153, 2049, 8192, 524288]
        let edges = [ring - 1, ring, ring + 1, 2 * ring - 1, 2 * ring, 2 * ring + 1]
        for cap in Set(cases + edges).sorted() {
            let kv = KVLayout(cap: cap)
            precondition(kv.starts.count == 48)
            // In the expanded graph every sixth visit is global, including each pass of the core.
            var end = 0
            for v in 0..<48 {
                let global = v % 6 == 5
                let start = end
                end += (global ? cap : min(cap, ring)) * 2048
                precondition(kv.starts[v] == start)
                for pos in Array(0..<min(cap, 2 * ring + 2)) + [cap - 1] {
                    let address = kv.offset(visit: v, pos: pos)
                    let row = global ? pos : pos % ring
                    precondition(address == start + row * 2048)
                    precondition(address >= start && address + 2048 <= end)
                }
            }
            precondition(kv.bytes == end)
            print("capacity \(cap) [S], combined KV bytes \(kv.bytes * 2) [M]")
        }
    }
}
