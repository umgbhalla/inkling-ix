// Hash the verifier's live prefix only after timing. The last committed output
// is the next input. Speculative rows at or after it are unreachable.
extension Engine {
    func committedDigest(_ end: Int, firstLane: Int) -> String {
        var digest = SHA256()
        func part(_ b: MTLBuffer, _ offset: Int, _ n: Int) {
            precondition(offset >= 0 && offset + n <= b.length)
            digest.update(bufferPointer: UnsafeRawBufferPointer(start: b.contents() + offset, count: n))
        }
        for (v, layer) in VisitPlan.layers.enumerated() {
            let lane = v < 18 ? firstLane : 0
            let global = GLOBAL.contains(layer)
            let start = global ? 0 : max(0, end - KVLayout.window)
            for buffer in [keys, values] {
                var pos = start
                while pos < end {
                    let count = global ? end - pos : min(end - pos, KVLayout.ring - pos % KVLayout.ring)
                    part(buffer, lane * kv.bytes + kv.offset(visit: v, pos: pos), count * KVLayout.rowBytes)
                    pos += count
                }
            }
            for stream in 0..<4 {
                let ring = history(v, stream, lane)
                for p in max(0,end-3)..<end { part(ring.0, ring.1 + p % KVLayout.past * H * 4, H * 4) }
            }
        }
        return digest.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
