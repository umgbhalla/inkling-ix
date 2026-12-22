
// Read committed feature rows only. A pending catchUp must have completed.
extension Drafter {
    func draftRows(through end: Int) -> String {
        precondition(ready == end && shape.sliding)
        var digest = RowHash()
        let oldest = max(0, end - (shape.window - 1))
        for layer in 0..<shape.layers {
            for store in [keys, values] {
                let part = cache(store, layer)
                digest.ring(part.0, part.1, 2048, Self.kvRows, oldest, end)
            }
        }
        return digest.done()
    }
}
