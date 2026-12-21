import Foundation
import CoreML
setbuf(stdout, nil)
// Usage: ane_load <model.mlmodelc> <seconds>
let args = CommandLine.arguments
let path = args[1]
let dur = args.count > 2 ? (Double(args[2]) ?? 5.0) : 5.0
let cfg = MLModelConfiguration(); cfg.computeUnits = .all
let model = try! MLModel(contentsOf: URL(fileURLWithPath: path), configuration: cfg)
let desc = model.modelDescription
let inName = desc.inputDescriptionsByName.keys.sorted().first!
let outName = desc.outputDescriptionsByName.keys.sorted().first!
let con = desc.inputDescriptionsByName[inName]!.multiArrayConstraint!
let outCon = desc.outputDescriptionsByName[outName]!.multiArrayConstraint!
let inShape = con.shape.map{$0.intValue}
let outShape = outCon.shape.map{$0.intValue}
let input = try! MLMultiArray(shape: con.shape, dataType: con.dataType)
let provider = try! MLDictionaryFeatureProvider(dictionary: [inName: input])
for _ in 0..<5 { _ = try! model.prediction(from: provider) }
let M = inShape.count >= 2 ? inShape[inShape.count-2] : 1
let K = inShape[inShape.count-1]
let N = outShape[outShape.count-1]
let flops = 2.0 * Double(M) * Double(K) * Double(N)
let t0 = CFAbsoluteTimeGetCurrent()
var n = 0
while CFAbsoluteTimeGetCurrent() - t0 < dur {
    _ = try! model.prediction(from: provider)
    n += 1
}
let dt = CFAbsoluteTimeGetCurrent() - t0
print(String(format: "ane_load shape=%dx%dx%d preds=%d wall=%.2fs avg_TFLOPS=%.2f ms_per=%.3f", M, K, N, n, dt, flops*Double(n)/dt/1e12, dt/Double(n)*1000))
