/// Drafts by copying. When the last tokens already occurred earlier, guess that the text goes on as it did there.
/// A wrong guess costs time, never a token: the engine keeps only guesses that equal its own greedy picks.
struct CopyDraft {
    private(set) var tokens: [Int] = []
    private var seen: [Int: Int] = [:]  // hash of 4 tokens -> index just after their latest occurrence
    private var from = 0
    /// How many of the last tokens equal the ones before the copy source, at most 64.
    private(set) var match = 0

    mutating func append(_ id: Int) {
        tokens.append(id)
        let n = tokens.count
        match = 0
        guard n >= 4 else { return }
        let key = tokens[(n - 4)...].reduce(0) { $0 &* 1_000_003 &+ $1 }
        if let end = seen.updateValue(n, forKey: key) {
            from = end
            while match < 64, match < end, tokens[end - 1 - match] == tokens[n - 1 - match] { match += 1 }
        }
    }

    /// Guesses for one step, more after a longer match. Small steps are dear: 4 tokens cost about 2.3 single steps,
    /// 8 about 3.8 [M], so short matches are not worth a try.
    func guesses(limit: Int) -> [Int] {
        let want = min(limit, match < 8 ? 0 : match < 16 ? 3 : match < 32 ? 7 : match < 48 ? 15 : KVLayout.draft - 1)
        var out: [Int] = []
        for i in 0..<max(want, 0) { out.append(from + i < tokens.count ? tokens[from + i] : out[from + i - tokens.count]) }
        return out
    }
}
