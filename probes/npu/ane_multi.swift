import Foundation
import CoreML
import Darwin
setbuf(stdout, nil)
// Usage: ane_multi <model.mlmodelc> <count>
let args = CommandLine.arguments
let path = args[1]
let count = Int(args[2]) ?? 8
func rssMB() -> Double {
    var info = task_vm_info_data_t()
    var cnt = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(cnt)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &cnt) } }
    if kr != KERN_SUCCESS { return -1 }
    return Double(info.phys_footprint) / 1e6
}
let cfg = MLModelConfiguration(); cfg.computeUnits = .all
let url = URL(fileURLWithPath: path)
var models: [MLModel] = []
let t0 = CFAbsoluteTimeGetCurrent()
for i in 0..<count {
    do {
        let m = try MLModel(contentsOf: url, configuration: cfg)
        models.append(m)
    } catch {
        print("LOAD_FAIL at \(i): \(error)"); break
    }
    if i == 0 || i == count-1 { print(String(format: "loaded=%d rss_mb=%.1f elapsed_s=%.2f", models.count, rssMB(), CFAbsoluteTimeGetCurrent()-t0)) }
}
print(String(format: "loaded_total=%d rss_mb=%.1f load_s=%.2f", models.count, rssMB(), CFAbsoluteTimeGetCurrent()-t0))
var ok = 0
if let first = models.first {
    let desc = first.modelDescription
    let inName = desc.inputDescriptionsByName.keys.sorted().first!
    let outName = desc.outputDescriptionsByName.keys.sorted().first!
    let con = desc.inputDescriptionsByName[inName]!.multiArrayConstraint!
    let inp = try! MLMultiArray(shape: con.shape, dataType: con.dataType)
    let prov = try! MLDictionaryFeatureProvider(dictionary: [inName: inp])
    let t1 = CFAbsoluteTimeGetCurrent()
    for m in models {
        if let o = try? m.prediction(from: prov), o.featureValue(for: outName) != nil { ok += 1 }
    }
    print(String(format: "predict_ok=%d/%d predict_s=%.2f rss_mb=%.1f", ok, models.count, CFAbsoluteTimeGetCurrent()-t1, rssMB()))
}
