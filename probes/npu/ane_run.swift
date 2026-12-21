import Foundation
import CoreML
setbuf(stdout, nil)

// Usage: ane_run <model.mlmodelc> <units all|cpuAndNe|cpuOnly> <runs> <warmup> [input.bin] [output.bin]
let args = CommandLine.arguments
if args.count < 5 {
    print("usage: ane_run <model.mlmodelc> <units> <runs> <warmup> [input.bin] [output.bin]")
    exit(2)
}
let path = args[1]
let unitsArg = args[2]
let runs = Int(args[3]) ?? 100
let warmup = Int(args[4]) ?? 10
let inputPath = args.count > 5 ? args[5] : ""
let outputPath = args.count > 6 ? args[6] : ""

let cfg = MLModelConfiguration()
switch unitsArg {
case "all": cfg.computeUnits = .all
case "cpuAndNe": cfg.computeUnits = .cpuAndNeuralEngine
case "cpuOnly": cfg.computeUnits = .cpuOnly
case "cpuAndGpu": cfg.computeUnits = .cpuAndGPU
default: cfg.computeUnits = .all
}
let url = URL(fileURLWithPath: path)
let model: MLModel
let loadT0 = CFAbsoluteTimeGetCurrent()
do { model = try MLModel(contentsOf: url, configuration: cfg) } catch {
    print("LOAD_FAIL \(error)"); exit(3)
}
let loadMs = (CFAbsoluteTimeGetCurrent() - loadT0) * 1000
print(String(format: "LOAD_MS %.2f", loadMs))
let desc = model.modelDescription
let inputName = desc.inputDescriptionsByName.keys.sorted().first!
let outputName = desc.outputDescriptionsByName.keys.sorted().first!
let inputConstraint = desc.inputDescriptionsByName[inputName]!.multiArrayConstraint!
let shape = inputConstraint.shape
let dtype = inputConstraint.dataType
let count = shape.reduce(1) { $0 * $1.intValue }
print("input=\(inputName) shape=\(shape.map{$0.intValue}) dtype=\(dtype.rawValue) output=\(outputName)")

let input = try! MLMultiArray(shape: shape, dataType: dtype)
if !inputPath.isEmpty {
    let data = try! Data(contentsOf: URL(fileURLWithPath: inputPath))
    let elemSize: Int
    switch dtype {
    case .float32: elemSize = 4
    case .float16: elemSize = 2
    case .int32: elemSize = 4
    case .double: elemSize = 8
    default: elemSize = 4
    }
    data.copyBytes(to: input.dataPointer.assumingMemoryBound(to: UInt8.self), count: min(data.count, count*elemSize))
} else {
    let p = input.dataPointer
    if dtype == .float16 {
        let hp = p.bindMemory(to: UInt16.self, capacity: count)
        for i in 0..<count { hp[i] = Float16(Float((i % 17) - 8) * 0.125).bitPattern }
    } else if dtype == .float32 {
        let fp = p.bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { fp[i] = Float((i % 17) - 8) * 0.125 }
    }
}
let provider = try! MLDictionaryFeatureProvider(dictionary: [inputName: input])
var out: MLFeatureProvider? = nil
for _ in 0..<warmup { out = try? model.prediction(from: provider) }
if out == nil { print("PREDICT_FAIL"); exit(4) }

var ts: [Double] = []
ts.reserveCapacity(runs)
for _ in 0..<runs {
    let t0 = CFAbsoluteTimeGetCurrent()
    out = try! model.prediction(from: provider)
    ts.append((CFAbsoluteTimeGetCurrent() - t0) * 1e6)
}
ts.sort()
let p50 = ts[ts.count/2]
let p90 = ts[ts.count*9/10]
let p99 = ts[ts.count*99/100]
let minv = ts[0], maxv = ts[ts.count-1]
let mean = ts.reduce(0,+) / Double(ts.count)
print(String(format: "TIMING us p50=%.2f p90=%.2f p99=%.2f min=%.2f max=%.2f mean=%.2f", p50, p90, p99, minv, maxv, mean))

if let o = out {
    let om = o.featureValue(for: outputName)!.multiArrayValue!
    let oc = om.count
    if !outputPath.isEmpty {
        let od = om.dataPointer
        let es: Int = om.dataType == .float16 ? 2 : 4
        let d = Data(bytes: od, count: oc*es)
        try? d.write(to: URL(fileURLWithPath: outputPath))
    }
    if om.dataType == .float16 {
        let hp = om.dataPointer.bindMemory(to: UInt16.self, capacity: oc)
        print("out0=\(Float(Float16(bitPattern: hp[0]))) bits=0x\(String(hp[0], radix:16)) count=\(oc)")
    } else if om.dataType == .float32 {
        let fp = om.dataPointer.bindMemory(to: Float.self, capacity: oc)
        print("out0=\(fp[0]) bits=0x\(String(fp[0].bitPattern, radix:16)) count=\(oc)")
    }
}
