"""Generate the private step-comparison host, leaving the checkout alone."""
from pathlib import Path
import sys


def insert(text, needle, replacement):
    if text.count(needle) != 1:
        raise ValueError(f"unexpected source around {needle}")
    return text.replace(needle, replacement)


def prepare(engine):
    engine = insert(engine, "    let headAvailable: Bool", """    let headAvailable: Bool
    private var prepared: (path: String, weights: Ref, rows: Ref, count: UInt32)?
    private(set) var projectedSteps = 0""")
    engine = insert(engine, "        headFargsP[1] = 1; headFargsP[2] = 1", """
        headFargsP[1] = 1; headFargsP[2] = 1
        let dir = URL(fileURLWithPath: library).deletingLastPathComponent()
        let variant = dir.lastPathComponent
        precondition(headAvailable && (pipes["gemm_step"]?.maxTotalThreadsPerThreadgroup ?? 0) >= 512)
        if variant != "base" {
            let start = ProcessInfo.processInfo.systemUptime
            precondition(["linear", "packed"].contains(variant))
            let kernel = variant + "_step"
            precondition((pipes[kernel]?.maxTotalThreadsPerThreadgroup ?? 0) >= 512)
            let files = dir.deletingLastPathComponent().appendingPathComponent("tables")
            let full = VOCAB / 16 * 16
            func load(_ name: String, _ bytes: Int) -> Ref {
                let data = try! Data(contentsOf: files.appendingPathComponent(name), options: .alwaysMapped)
                precondition(data.count == bytes)
                let buffer = make(bytes)
                data.copyBytes(to: buffer.contents().assumingMemoryBound(to: UInt8.self), count: bytes)
                return (buffer, 0)
            }
            let count = try! Data(contentsOf: files.appendingPathComponent("compact")).withUnsafeBytes {
                $0.loadUnaligned(as: UInt32.self)
            }
            precondition(count % 16 == 0 && count <= full)
            let n = variant == "packed" ? count : 0
            let weights = load(variant, full * H * 2 - Int(n) * H / 2)
            // Linear has no row lookup. Bind an unused existing buffer for that slot.
            let rows = variant == "packed" ? load("rows", full * 8) : (headCtrl, 0)
            prepared = (kernel, weights, rows, n)
            print("Setup", variant, (ProcessInfo.processInfo.systemUptime - start) * 1000, "ms [M]")
        }""")
    old = '            gemv("unembed.weight", at("y"), at("logits"), rows: rows, round: false)'
    return insert(engine, old, """            if let p = prepared {
                let args = SIMD4(UInt32(H), p.count, UInt32(arena.size / 4), UInt32(active.count))
                // The isolated projection uses the same argument slot as gemm_step.
                // Bind the extra map after it. group writes the args at buffers.count.
                enc.setBuffer(p.rows.0, offset: p.rows.1, index: 4)
                group(p.path, [p.weights, at("y"), at("logits")], args, rows / 16,
                      by: 512, token: active.lowerBound)
                projectedSteps += 1
            } else {
""" + "    " + old + """
            }""")


def verify(steps):
    return insert(steps, "        if prefill {\n            let label", """        precondition(!prefill && [4, 8].contains(width) && paired)
        precondition(engines.map { $0.projectedSteps }.sorted() == [0, count])
        print("Prepared dispatches", count, "[M]")
        if prefill {
            let label""")


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    (directory / "Engine.swift").write_text(prepare(Path("engine/Engine.swift").read_text()))
    (directory / "steps.swift").write_text(verify(Path("probes/chunk-mm/steps.swift").read_text()))
