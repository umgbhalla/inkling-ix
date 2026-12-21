// Compile with Engine.swift, Profile.swift and Weights.swift. This check does not load a model.
@main
struct CheckKVLayout {
    static func main() {
        for cap in [1, 64, 1023, 1024, 1025, 1055, 1056, 1057, 2049, 8192, 524288] {
            let kv = KVLayout(cap: cap)
            precondition(kv.starts.count == 48)
            // In the expanded graph every sixth visit is global, including each pass of the core.
            var end = 0
            for v in 0..<48 {
                let global = v % 6 == 5
                let start = end
                end += (global ? cap : min(cap, 1056)) * 2048
                precondition(kv.starts[v] == start)
                for pos in Array(0..<min(cap, 2050)) + [cap - 1] {
                    let address = kv.offset(visit: v, pos: pos)
                    let row = global ? pos : pos % 1056
                    precondition(address == start + row * 2048)
                    precondition(address >= start && address + 2048 <= end)
                }
            }
            precondition(kv.bytes == end)
            print("capacity \(cap) [S], combined KV bytes \(kv.bytes * 2) [M]")
        }
    }
}
