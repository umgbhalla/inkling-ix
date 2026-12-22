"""Add timers to a scratch copy of the stock CLI for separate control diagnostics."""
from pathlib import Path
import sys

source = Path("engine/main.swift").read_text()
dest = Path(sys.argv[1])
if dest.exists() or dest.name != "main.swift":
    raise SystemExit("supply a new scratch main.swift")


def edit(old, new):
    global source
    if source.count(old) != 1:
        raise ValueError("engine/main.swift changed")
    source = source.replace(old, new)


edit('let library = URL(fileURLWithPath: args[0]).deletingLastPathComponent().appendingPathComponent("ix.metallib").path',
     'let library = ProcessInfo.processInfo.environment["IX_LIBRARY"]!')
edit("    let t1 = ProcessInfo.processInfo.systemUptime", """
    var checkGPU = 0.0, draftGPU = 0.0, draftWall = 0.0, checkWall = 0.0
    var lookupWall = 0.0, lookupCalls = 0, plain = 0
    let t1 = ProcessInfo.processInfo.systemUptime""")
edit("        let pos = text.tokens.count - 1\n        cb.commit()",
     "        let pos = text.tokens.count - 1, checkStart = now()\n        cb.commit()")
edit("        return n\n    }\n    /// Steps", """        checkGPU += (cb.gpuEndTime - cb.gpuStartTime) * 1000
        checkWall += now() - checkStart
        return n
    }
    /// Steps""")
edit("        let copies = drafting ? text.guesses(limit: limit) : []", """
        let beginLookup = now()
        let copies = drafting ? text.guesses(limit: limit) : []
        if drafting {
            lookupWall += now() - beginLookup
            lookupCalls += 1
        }""")
edit("            gpu += d.gpu", """            draftWall += now() - t
            draftGPU += d.gpu * 1000
            gpu += d.gpu""")
edit("                issued += 1", "                plain += 1\n                issued += 1")
edit("    if mode == \"profile\" {", """    let diagnostic: [String:Double] = [
        "decodeMS": wall * 1000, "gpuMS": gpu * 1000, "plain": Double(plain),
        "lookupCalls": Double(lookupCalls), "lookupMS": lookupWall,
        "draftCalls": Double(neural.steps), "draftWall": draftWall, "draftGPU": draftGPU,
        "copyCalls": Double(steps), "checkCalls": Double(neural.steps + steps),
        "checkGPU": checkGPU, "checkWall": checkWall]
    print("state", engine.committedDigest(end - 1, firstLane: 0))
    print(String(decoding: try! JSONSerialization.data(withJSONObject: diagnostic, options: [.sortedKeys]), as: UTF8.self))
    if mode == "profile" {""")
dest.write_text(source)
