
// Called only by the separate state observer, after all target buffers have completed.
extension Engine {
    func targetRows(through end: Int) -> [String] {
        precondition(end <= cap && end > 0)
        var global = RowHash(), local = RowHash(), conv = RowHash()
        for (visit, layer) in VisitPlan.layers.enumerated() {
            for store in [keys, values] {
                if GLOBAL.contains(layer) {
                    global.take(store, kv.offset(visit: visit, pos: 0), end * KVLayout.rowBytes)
                } else {
                    local.ring(store, kv.starts[visit], KVLayout.rowBytes, KVLayout.ring,
                               max(0, end - (KVLayout.window - 1)), end)
                }
            }
            for stream in 0..<4 {
                let part = history(visit, stream, 0)
                // K and V have fewer channels but the same physical row stride.
                let channels = stream < 2 ? 1024 : H
                for pos in max(0, end - 3)..<end {
                    conv.take(part.0, part.1 + pos % KVLayout.past * H * 4, channels * 4)
                }
            }
        }
        return [global.done(), local.done(), conv.done()]
    }
}
