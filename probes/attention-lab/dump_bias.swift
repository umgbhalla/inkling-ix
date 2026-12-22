import Foundation
import Metal
@main
struct DumpBias {
    static func main() {
        let args = CommandLine.arguments
        let engine = Engine(model: args[1], library: args[2], cap: 64, chunk: 1)
        engine.setToken(Int(args[3])!)
        var done = false
        engine.onVisit = { v, _ in
            if v == 0 {
                let p = engine.floats("bias", 24 * 1024)
                let data = Data(bytes: p.baseAddress!, count: 24 * 1024 * 4)
                try! data.write(to: URL(fileURLWithPath: args[4]))
                done = true
            }
        }
        let cb = engine.step(pos: 0, head: false)
        cb.commit()
        cb.waitUntilCompleted()
        if let e = cb.error { fatalError("\(e)") }
        print("done", done)
    }
}
