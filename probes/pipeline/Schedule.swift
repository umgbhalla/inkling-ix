// The scheduler has no Metal dependency. Positions include the prompt. A block's first
// token is either the last commitment or an unverified child of the preceding block.
import Foundation

enum Policy: String, CaseIterable {
    case wavefront, loopspec, copyloop
}

enum Exit: String, CaseIterable {
    case direct, coda, p1, free
}

struct Plan {
    let policy: Policy
    let exit: Exit
    let tail: Int
    let draftDepth: Int

    init(_ policy: Policy, _ exit: Exit, tail: Int = 0, draftDepth: Int = 1) {
        precondition((0...6).contains(tail) && (policy == .copyloop || tail == 0))
        precondition(draftDepth == 1 || (policy == .wavefront && draftDepth == 2 && exit != .p1))
        self.policy = policy
        self.exit = exit
        self.tail = tail
        self.draftDepth = draftDepth
    }

    var fork: Bool { policy == .loopspec }
    var adapted: Bool { exit == .p1 }
    var earlyCoda: Bool { exit == .coda || exit == .p1 }
    var lanes: Int { fork ? 5 : earlyCoda ? draftDepth + 1 : 1 }

    func needsExit(_ depth: Int) -> Bool {
        depth == 3 || (exit != .free && (depth == draftDepth || (fork && depth == 2)))
    }
}

struct Block: Equatable {
    // One insertion per tick on the main branch and at most one fallback.
    // A block lives for three ticks, so four tickets per branch suffice.
    let ticket: Int
    let pos: Int
    var ids: [Int]
    var depth = 0
    var end: Int { pos + ids.count }
}

struct ScheduleCounts: Codable {
    var ticks = 0, checkCalls = 0, draftCalls = 0, fallbackCalls = 0
    var primary = 0, fallback = 0, restart = 0, forks = 0, accepted = 0
    var copied = 0, survived = 0, checkedCopies = 0, keptCopies = 0, truncated = 0
    var entered = 0, coreRows = 0, codaRows = 0, largest = 0
}

struct Sweep {
    let chain: [Block]           // sorted by increasing position, decreasing depth
    let alternate: Block?        // depth-two proposal for the oldest block's immediate successor
    let side: Int                // active first-pass cache, 0 or 1

    var all: [Block] { alternate.map { chain + [$0] } ?? chain }
    var verifies: Bool { chain[0].depth == 2 }
}

struct Picks {
    // One greedy readout per input row, indexed by the block's unique ticket.
    var byTicket: [Int: [Int]] = [:]
    subscript(_ b: Block) -> [Int] { byTicket[b.ticket]! }
}

struct Schedule {
    let plan: Plan
    let end: Int
    let stop: Int?
    let oracle: [Int]?          // diagnostic prompt + full output, used only for guesses
    private(set) var text: [Int]
    private(set) var counts = ScheduleCounts()
    private var chain: [Block] = []
    private var alternate: Block?
    private var side = 0

    init(plan: Plan, prompt: [Int], first: Int, count: Int, stop: Int?, oracle: [Int]? = nil) {
        precondition(!prompt.isEmpty && count > 0)
        precondition(plan.exit != .free || oracle != nil)
        self.plan = plan
        self.stop = stop
        self.oracle = oracle
        end = prompt.count + count
        text = prompt + [first]
        if !done { admit(first, at: prompt.count) }
    }
    var done: Bool { text.count == end || text.last == stop }
    var firstLane: Int { 3 * side }
    var sweep: Sweep {
        precondition(!done && chain[0].pos == text.count - 1 && chain[0].ids[0] == text.last)
        return Sweep(chain: chain, alternate: alternate, side: side)
    }

    // CopyLoop's longest suffix, rightmost source, static continuation. A match may overlap
    // the suffix. Only tokens already present at admission can be copied.
    static func lookup(_ x: [Int], limit: Int) -> [Int] {
        let n = x.count
        guard limit > 0 && n > 1 else { return [] }
        for k in stride(from: min(4, n - 1), through: 1, by: -1) {
            for e in stride(from: n - 1, through: k, by: -1) where x[e-1] == x[n-1] {
                if x[(e-k)..<e].elementsEqual(x.suffix(k)) {
                    return Array(x[e..<min(e + limit, n)])
                }
            }
        }
        return []
    }

    private mutating func admit(_ head: Int, at pos: Int) {
        // The final output never becomes an input. The head is always kept.
        guard pos < end - 1 else { return }
        var ids = [head]
        if plan.tail > 0 {
            var context = text
            for b in chain { context += b.ids.dropFirst(max(0, text.count - b.pos)) }
            if pos == context.count { context.append(head) }
            precondition(context.count == pos + 1 && context.last == head)
            let more = Self.lookup(context, limit: min(plan.tail, end - pos - 2))
            ids += more
            counts.copied += more.count
        }
        chain.append(Block(ticket: counts.ticks % 4, pos: pos, ids: ids))
    }

    private func prediction(_ b: Block, _ i: Int, _ out: Picks) -> Int {
        if let oracle { return oracle[b.pos + i + 1] }
        return out[b][i]
    }

    // Commit in causal order. At the first wrong prediction erase every younger block,
    // except for the LoopSpec fallback which already computed a matching first pass.
    private mutating func verify(_ b: Block, _ out: Picks) {
        counts.checkCalls += 1
        let target = out[b]
        precondition(b.pos == text.count - 1 && target.count == b.ids.count)
        counts.checkedCopies += b.ids.count - 1
        for j in b.ids.indices {
            let t = target[j]
            let copied = j + 1 < b.ids.count
            let proposal = copied ? b.ids[j + 1] : chain.first?.ids.first
            text.append(t)
            if t == proposal {
                counts.accepted += 1
                if copied { counts.keptCopies += 1 } else { counts.primary += 1 }
            }
            if done { return }
            if t == proposal { continue }
            if let other = alternate, other.pos == text.count - 1 && other.ids[0] == t {
                side ^= 1
                counts.fallback += 1
                counts.accepted += 1
                chain = [other]
            } else {
                counts.restart += 1
                chain.removeAll(keepingCapacity: true)
                admit(t, at: text.count - 1)
            }
            return
        }
    }

    mutating func finish(_ out: Picks) {
        let run = sweep
        counts.ticks += 1
        let rows = run.all.reduce(0) { $0 + $1.ids.count }
        let entered = run.all.filter { $0.depth == 0 }.reduce(0) { $0 + $1.ids.count }
        counts.entered += entered
        counts.coreRows += rows + (plan.adapted ? entered : 0)
        counts.largest = max(counts.largest, rows + (plan.adapted ? entered : 0))
        for b in run.all {
            let d = b.depth + 1
            if d == 3 || (plan.earlyCoda && plan.needsExit(d)) { counts.codaRows += b.ids.count }
            if d == plan.draftDepth && plan.exit != .free { counts.draftCalls += 1 }
            if d == 2 && plan.fork { counts.fallbackCalls += 1 }
        }
        for i in chain.indices { chain[i].depth += 1 }
        if alternate != nil { alternate!.depth += 1 }

        if plan.policy == .copyloop && chain.last!.depth == 1 {
            var fresh = chain.removeLast()
            let original = fresh.ids.count
            var n = 1
            while n < original && fresh.ids[n] == prediction(fresh,n - 1,out) { n += 1 }
            counts.survived += n - 1
            counts.truncated += original - n
            fresh.ids.removeLast(original - n)
            chain.append(fresh)
        }
        if run.verifies {
            let parent = chain.removeFirst()
            verify(parent, out)
        }
        alternate = nil
        if done { return }
        guard let last = chain.last, last.depth == plan.draftDepth else { return }

        if plan.fork && chain.count == 2 {
            let parent = chain[0]
            precondition(parent.depth == 2 && last.pos == parent.end)
            let alt = prediction(parent, 0, out)
            if alt != last.ids[0] {
                alternate = Block(ticket: 4 + counts.ticks % 4, pos: last.pos, ids: [alt])
                counts.forks += 1
            }
        }
        if last.end < end - 1 {
            // In CopyLoop this is the shallow prediction at the final survivor.
            admit(prediction(last,last.ids.count - 1,out), at: last.end)
        }
    }
}
