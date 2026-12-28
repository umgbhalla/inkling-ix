"""Instrument temporary Swift sources. Keep production submission and wait order."""
from pathlib import Path
import sys

dest = Path(sys.argv[1])


def edit(path, changes):
    text = Path("engine", path).read_text()
    for before, after in changes:
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    (dest / path).write_text(text)


edit("Drafter.swift", [
    ("    func finish() ->", """    var interval: Interval { Interval(cb) }
    func finish() ->""")
])

edit("Writer.swift", [
    ("    private func retire() { let cb = running.removeFirst(); finish(cb); gpu += cb.gpuEndTime - cb.gpuStartTime }",
     """    let trace = GapTrace()
    private func retire() {
        let cb = running.removeFirst()
        finish(cb)
        let span = Interval(cb)
        gpu += span.end - span.start
        trace.retired.append(span)
    }"""),
    ("Thread.sleep(forTimeInterval: rest); busy = 0",
     "trace.rest(rest); busy = 0"),
    ("        while !running.isEmpty { retire() }\n    }\n\n    /// Wait",
     """        while !running.isEmpty { retire() }
        trace.promptCount = trace.retired.count
        trace.promptGPU = gpu
    }

    /// Wait"""),
    ("        while text.tokens.count < total, !done {", """        while text.tokens.count < total, !done {
            if trace.longRun && trace.rounds.count == 10 { end = text.tokens.count; break }
            let burst = gpu + (trace.longRun ? 0 : trace.promptGPU)
            if burst >= 1.80 { end = text.tokens.count; break }"""),
    ("                if !drafter.commitPending(after: anchor, at: pos) {",
     """                let deferred = drafter.commitPending(after: anchor, at: pos)
                if !deferred {"""),
    ("                if !encoded.contains(where:",
     """                let startMS = now() - t
                if !encoded.contains(where:"""),
    ("                gpu += d.gpu", """                gpu += d.gpu
                // startDeferred replaces drafter.cb while the check runs.
                let draft = drafter.interval"""),
    ("neural.ms + now() - t)", """neural.ms + now() - t)
                trace.rounds.append(Round(pos: pos, k: k, accepted: n, prepared: hit,
                                          draft: draft, cpuMS: startMS, index: trace.retired.count - 1,
                                          deferred: deferred, wallMS: now() - t))"""),
    ("        text.cut(to: end)", """        trace.totalGPU = trace.promptGPU + gpu
        trace.copies = copied.steps
        text.cut(to: end)""")
])
