// Greedy Instruct draft recorder. The only changed dispatch echoes the
// selector shortlist from the actual greedy predecessor at each slot.
import Foundation
import Metal

setbuf(stdout, nil)
struct Recording: Decodable {
    let name, ids: String
    let prompt_tokens: Int
    let clean, guessing: Bool
    let temp: Double?
}
func tokens(_ s: String) -> [Int] { s.split(whereSeparator: \.isWhitespace).map { Int($0)! } }
let args = CommandLine.arguments
precondition((2...3).contains(args.count), "record CATEGORY/raw/NAME.json [anchors]")
let source = URL(fileURLWithPath:args[1])
let run = try JSONDecoder().decode(Recording.self,from:Data(contentsOf:source))
precondition(run.clean && run.guessing && (run.temp ?? 0)==0)
let dir = source.deletingLastPathComponent().deletingLastPathComponent()
let prefix = tokens(try String(contentsOf:dir.appendingPathComponent("ids/"+run.name+".ids"),encoding:.utf8))
let output = tokens(run.ids)
let count = min(args.count==3 ? Int(args[2])! : 96,output.count-7)
precondition(prefix.count==run.prompt_tokens && count>0 && count<=160)
let ids = prefix + output
let end = prefix.count+count
precondition(end <= 512 && ids.allSatisfy { (0..<VOCAB).contains($0) })
let folder = URL(fileURLWithPath:args[0]).deletingLastPathComponent()
let models = NSHomeDirectory()+"/models/"
let library = "engine/build-instruct/"
let engine = Engine(model:models+"Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors",
                    library:library+"ix.metallib",cap:end+8,chunk:128)
let capture = try engine.device.makeLibrary(URL:folder.appendingPathComponent("capture.metallib"))
let recorder = try engine.device.makeComputePipelineState(function:capture.makeFunction(name:"draft_pick")!)
let drafter = Drafter(path:models+"Inkling-2-Mini-DFlash2-RedHat/model.safetensors",
                      rough:library+"draft_head.bin",engine:engine)
engine.drafter = drafter
var used = 0.0
// The target uses causal attention and convolution. Prepare its feature
// ring once. Rewind only the draft KV cursor before the first anchor.
for pos in stride(from:0,to:end-1,by:128) {
    precondition(used < 1.4)
    let cb = engine.step(pos:pos,prompt:ids[pos..<min(pos+128,end-1)],heads:0)
    cb.commit()
    cb.waitUntilCompleted()
    if let error = cb.error { throw error }
    used += cb.gpuEndTime - cb.gpuStartTime
}
drafter.catchUp(to:0)
print("[S] name=\(run.name) prompt=\(prefix.count) anchors=\(count) format=position,then_seven_groups_of_four_ids_and_four_probabilities")
for pos in prefix.count..<end {
    if used >= 1.65 { break }
    drafter.start(after:ids[pos],at:pos)
    let d = drafter.finish()
    used += d.gpu
    let data = drafter.candidates
    var fields = [String(pos)]
    for slot in 0..<7 {
        let offset = slot*32
        func id(_ j:Int) -> UInt32 { data[offset+2*j] }
        func score(_ j:Int) -> Float { Float(bitPattern:data[offset+2*j+1]) }
        let order = (0..<16).sorted { score($0) == score($1) ? $0<$1 : score($0)>score($1) }
        let four = order.prefix(4)
        precondition(id(order[0])==UInt32(d.ids[slot]) && Set(four.map(id)).count==4)
        for j in four { fields.append(String(id(j))) }
        for j in four { fields.append(String(d.confidence[slot]*exp(score(j)-score(order[0])))) }
    }
    print(fields.joined(separator:" "))
}
print("[M] gpu_s=\(used)")
