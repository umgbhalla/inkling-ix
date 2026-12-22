// Compare an arbitrary early predictor with a causal greedy oracle. No GPU needed.
import Foundation

@main enum TestSchedule {
    static func main() {
        precondition(Schedule.lookup([1,2,1,2,1,2],limit:6) == [1,2])
        precondition(Schedule.lookup([1,2,3,1,2,4,1,2],limit:2) == [4,1])
        precondition(Schedule.lookup([4,2,1],limit:6).isEmpty)
        precondition(Schedule.lookup([3,4,3,8,3],limit:6) == [8,3])
        var cases = 0, forks = 0, fallbacks = 0, misses = 0, screened = 0, kept = 0
        let plans = [Plan(.wavefront,.coda),Plan(.wavefront,.direct,draftDepth:2),
                     Plan(.loopspec,.direct),Plan(.loopspec,.p1),
                     Plan(.copyloop,.coda,tail:2),Plan(.copyloop,.direct,tail:6),Plan(.copyloop,.p1,tail:6)]
        for seed in 0..<18 {
            let prompt = (0..<(4+seed)).map { ($0*7 + seed) % 5 }
            func predict(_ x: [Int]) -> Int {
                if seed % 3 == 0 { return x[x.count-3] }
                let sum = x.suffix(11).reduce(0) { ($0*13 + $1) % 97 }
                return (sum + seed + x.count*3) % 7
            }
            for cap in [1,2,3,4,5,6,9,13,17,32,33,41,96,153] {
                for stop: Int? in [nil,3] {
                    var gold = prompt
                    for _ in 0..<cap { gold.append(predict(gold)); if gold.last == stop { break } }
                    for plan in plans {
                        var s = Schedule(plan:plan,prompt:prompt,first:predict(prompt),count:cap,stop:stop)
                        while !s.done {
                            let run = s.sweep
                            precondition(run.chain.count <= 3 && run.chain.first!.pos == s.text.count-1)
                            precondition(run.alternate == nil || (run.verifies && run.alternate!.pos == s.text.count))
                            precondition(Set(run.all.map(\.ticket)).count == run.all.count)
                            var ctx = Array(s.text.dropLast()), results = Picks()
                            for b in run.all {
                                if b.ticket == run.alternate?.ticket { ctx = Array(s.text) }
                                precondition(ctx.count == b.pos && b.end <= s.end - 1)
                                var choices = [Int]()
                                for id in b.ids {
                                    ctx.append(id)
                                    let good = predict(ctx)
                                    let bad = (ctx.count + seed) % 4 == 0 && b.depth == 0
                                    let other = (ctx.count + seed) % 5 == 0 && b.depth == 1
                                    choices.append(bad || other ? (good+1)%7 : good)
                                }
                                results.byTicket[b.ticket] = choices
                            }
                            s.finish(results)
                            precondition(s.counts.ticks <= cap*3 && gold.starts(with:s.text))
                        }
                        precondition(s.text == gold)
                        forks += s.counts.forks
                        fallbacks += s.counts.fallback
                        misses += s.counts.restart
                        screened += s.counts.truncated
                        kept += s.counts.keptCopies
                        cases += 1
                    }
                }
            }
        }
        precondition(forks > 0 && fallbacks > 0 && misses > 0 && kept > 0 && screened > 0)
        print("passed \(cases) schedules, \(forks) forks, \(fallbacks) fallback wins, \(misses) resets, \(screened) screened, \(kept) kept copies [M]")
    }
}
