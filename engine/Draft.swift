/// Drafts by copying. When the last tokens already occurred earlier, guess that the text goes on as it did there.
/// A wrong guess costs time, never a token: the engine keeps only guesses that equal its own greedy picks.
struct CopyDraft {
    private(set) var tokens: [Int] = []
    private var seen: [Int: Int] = [:]  // hash of 4 tokens -> index just after their latest occurrence
    private var from = 0
    /// How many of the last tokens equal the ones before the copy source, at most 64.
    private(set) var match = 0
    /// Length of the prompt. A match inside it is no sign that the answer repeats itself: every turn of a chat ends in
    /// the same header.
    var prompt = 0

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

    /// Forget the tokens from index n on, and what was learned from them.
    mutating func cut(to n: Int) {
        guard n < tokens.count else { return }
        var kept = CopyDraft()
        for id in tokens[..<n] { kept.append(id) }
        kept.prompt = prompt
        self = kept
    }

    /// Guesses for one step, more after a longer match. Small steps are dear: 4 tokens cost about 1.8 single steps,
    /// 8 about 2.7 [M], so short matches are not worth a try.
    func guesses(limit: Int) -> [Int] {
        let match = min(self.match, tokens.count - prompt)
        let want = min(limit, match < 8 ? 0 : match < 16 ? 3 : match < 32 ? 7 : match < 48 ? 15 : KVLayout.draft - 1)
        var out: [Int] = []
        for i in 0..<max(want, 0) { out.append(from + i < tokens.count ? tokens[from + i] : out[from + i - tokens.count]) }
        return out
    }
}

/// Decides how many neural guesses to check, and when to stop drafting for a while. Affects speed only.
struct DraftPace {
    /// GPU ms of a step with 0...7 guesses (probes/chunk-mm/steps.swift). Only the ratios are used: the clock varies.
    static let step: [Double] = [15.1, 20.2, 24.0, 27.7, 31.2, 34.5, 38.0, 40.8]
    /// How often a guess is right, by the drafter's own confidence, once all before it were right (probes/speculation).
    static let edges: [Float] = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98]
    static let measured = [0.08, 0.22, 0.23, 0.31, 0.36, 0.46, 0.54, 0.66, 0.66, 0.81, 0.89]
    var right = measured
    /// Ms per token without drafting, followed while it is off.
    var plain = 15.1
    /// Steps left without drafting.
    private(set) var rest = 0
    private var pause = 8, recent = 10.0  // recent: ms saved per round, averaged
    /// CPU ms to encode a step that was not encoded ahead.
    var encode = 4.0
    /// How often each guess count was chosen lately.
    private var often: [Double] = [0.05, 0.2, 0.2, 0.2, 0.1, 0.1, 0.05, 0.1]
    private func chance(_ c: Float) -> Double { right[Self.edges.firstIndex { c < $0 } ?? Self.edges.count] }

    /// Next steps worth encoding ahead, likeliest first: how many of the guesses now being checked are kept, and the
    /// guess count after that.
    func ahead(_ confidence: ArraySlice<Float>) -> [(kept: Int, guesses: Int)] {
        var out: [(p: Double, kept: Int, guesses: Int)] = [], all = 1.0
        for (n, p) in (confidence.map(chance) + [0]).enumerated() {
            for k in 0...7 { out.append((all * (1 - p) * often[k], n, k)) }
            all *= p
        }
        return out.sorted { $0.p > $1.p }.map { ($0.kept, $0.guesses) }
    }

    /// The number of guesses that saves the most time. `ready`: guess counts with a step already encoded.
    mutating func choose(_ confidence: [Float], limit: Int, ready: Set<Int>) -> Int {
        var tokens = 1.0, chance = 1.0, best = 0, most = -Double.infinity
        for k in 0...min(limit, 7) {
            if k > 0 {
                chance *= self.chance(confidence[k - 1])
                tokens += chance
            }
            let saved = tokens * plain - Self.step[k] * plain / Self.step[0] - (ready.contains(k) ? 0 : encode)
            if saved > most { (best, most) = (k, saved) }
        }
        for k in 0...7 { often[k] += 0.1 * ((k == best ? 1 : 0.02) - often[k]) }
        return best
    }
    /// After a round of drafting and checking that took `ms` and gave `tokens`.
    mutating func learn(tokens: Int, ms: Double) {
        recent += 0.1 * (Double(tokens) * plain - ms - recent)
        if recent < 0 {
            rest = pause
            pause = min(2 * pause, 16)
            recent = 5
        } else if recent > 6 { pause = 8 }
    }
    mutating func rested(_ steps: Int = 1) { rest = max(rest - steps, 0) }
}
