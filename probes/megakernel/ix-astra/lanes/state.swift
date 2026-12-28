// Compare the same kernel library with and without the optional lane table.
// Drive identical prepared checks to avoid adaptive width differences.
import Foundation
import Metal

@main
struct StateCheck {
    static func main() throws {
        setbuf(stdout,nil)
        let folder = URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
        let control = folder.appendingPathComponent("control/ix.metallib")
        let variant = control.resolvingSymlinksInPath()
        precondition(variant != control)
        let ids = try String(contentsOfFile:"engine/tests/data/prompt.ids", encoding:.utf8)
            .split(whereSeparator: \.isWhitespace).map { Int($0)! }
        let models = NSHomeDirectory()+"/models/"
        let model = models+"Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
        let draft = models+"Inkling-2-Mini-DFlash2-RedHat/model.safetensors"
        let engines = [control,variant].map { lib in
            let e = Engine(model:model,library:lib.path,cap:128,chunk:9)
            precondition(e.headAvailable)
            let table = lib.deletingLastPathComponent().appendingPathComponent("draft_head.bin").path
            e.drafter = Drafter(path:draft,rough:table,engine:e)
            return e
        }
        let a = engines[0], b = engines[1]
        var used = 0.0, pos = 0
        func compare(_ name:String, _ x:MTLBuffer, _ y:MTLBuffer) {
            precondition(x.length == y.length && memcmp(x.contents(),y.contents(),x.length)==0,"Mismatch: \(name) at \(pos)")
        }
        for width in [1,2,5,8,9,4,6,7] {
            let initial = b.laneDispatches
            let input = Array(ids[pos..<(pos+width)])
            for e in engines {
                precondition(used < 1.5)
                let cb = e.prepare(pos:pos,count:width).fill(input)
                cb.commit()
                cb.waitUntilCompleted()
                if let error = cb.error { throw error }
                used += cb.gpuEndTime - cb.gpuStartTime
            }
            let count = b.laneDispatches-initial
            precondition(a.laneDispatches == 0 && count == ((4...8).contains(width) ? 48*6 : 0))
            compare("keys",a.keys,b.keys)
            compare("values",a.values,b.values)
            compare("history",a.history,b.history)
            compare("scratch",a.scratch,b.scratch)
            compare("generated",a.generated,b.generated)
            compare("token",a.token,b.token)
            // Keep only a prefix on some checks to exercise stale draft slots.
            pos += width == 8 || width == 5 ? width-2 : width
            let d = engines.map { e in
                let drafter = e.drafter!
                drafter.start(after:ids[pos],at:pos)
                let result = drafter.finish()
                used += result.gpu
                return result
            }
            let da = a.drafter!, db = b.drafter!
            for (x,y) in zip(da.probeBuffers,db.probeBuffers) { compare("draft features or KV",x,y) }
            precondition(da.ready == db.ready && da.hidden == db.hidden && d[0].ids == d[1].ids)
            precondition(d[0].confidence.map(\.bitPattern) == d[1].confidence.map(\.bitPattern))
            print("[M] width=\(width) pos=\(pos) lane_dispatches=\(count) target=draft_equal gpu_s=\(used)")
        }
    }
}
