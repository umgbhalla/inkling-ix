// Time of one token at far positions, without reading a long prompt first: the caches hold zeros, so the
// tokens mean nothing, but every step reads as many weights and cache rows as a real one.
//   context MODEL LIBRARY POSITION...
import Foundation
import Metal

func fail(_ message: String, status: Int32 = 2) -> Never { print(message); exit(status) }
let args = CommandLine.arguments, spots = args.dropFirst(3).map { Int($0)! }, steps = 24
let engine = Engine(model: args[1], library: args[2], cap: spots.max()! + steps)
for round in 0..<3 {  // the first round only warms up
    for start in round % 2 == 0 ? spots : spots.reversed() {
        engine.setToken(1000)
        var ms: [Double] = []
        for i in 0..<steps {
            let cb = engine.step(pos: start + i, head: true)
            cb.commit()
            cb.waitUntilCompleted()
            if let e = cb.error { fail("GPU error: \(e)", status: 1) }
            ms.append((cb.gpuEndTime - cb.gpuStartTime) * 1e3)
        }
        ms.sort()
        if round > 0 { print(String(format: "position %6d: median %.2f ms, fastest %.2f ms, %.1f tok/s by GPU time", start, ms[steps / 2], ms[0], 1e3 / ms[steps / 2])) }
        usleep(500_000)
    }
}
