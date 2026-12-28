"""Instrument temporary Swift sources. Keep the production submission and wait order."""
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
    ("    func start(after anchor: Int, at n: Int) {", """    private(set) var startMS = 0.0
    var interval: Interval { Interval(cb) }
    func start(after anchor: Int, at n: Int) {
        let begin = ProcessInfo.processInfo.systemUptime"""),
    ("        cb.commit()\n    }\n    func finish()", """        startMS = (ProcessInfo.processInfo.systemUptime - begin) * 1000
        cb.commit()
    }
    func finish()""")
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
    ("        while !running.isEmpty { retire() }\n    }\n\n    /// Wait",
     """        while !running.isEmpty { retire() }
        trace.promptCount = trace.retired.count
        trace.promptGPU = gpu
    }

    /// Wait"""),
    ("        while text.tokens.count < total, !done {", """        while text.tokens.count < total, !done {
            // Leave room for an in-flight plain step. Compare the completed prefix if cut short.
            if gpu + trace.promptGPU >= 1.80 { end = text.tokens.count; break }"""),
    ("                if let hit = here.first", """                let hits = neural.prepared
                if let hit = here.first"""),
    ("neural.ms + now() - t)", """neural.ms + now() - t)
                trace.rounds.append(Round(pos: pos, k: k, accepted: n, prepared: neural.prepared > hits,
                                          draft: drafter.interval, cpuMS: drafter.startMS,
                                          index: trace.retired.count - 1))"""),
    ("        text.cut(to: end)", """        trace.totalGPU = trace.promptGPU + gpu
        text.cut(to: end)""")
])

