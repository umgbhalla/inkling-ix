// Use the engine's public timestamp-counter mechanism in separate diagnostic passes.
import Foundation
import Metal

final class Profile {
    private let counter: MTLCounterSampleBuffer
    private var stages = [[String]]()
    init(_ device: MTLDevice) {
        let d = MTLCounterSampleBufferDescriptor()
        d.sampleCount = 4096
        d.counterSet = device.counterSets!.first { $0.name == MTLCommonCounterSet.timestamp.rawValue }!
        d.storageMode = .shared
        counter = try! device.makeCounterSampleBuffer(descriptor:d)
    }
    func nextStage(_ desc: MTLComputePassDescriptor) {
        let a = desc.sampleBufferAttachments[0]!
        a.sampleBuffer = counter
        a.startOfEncoderSampleIndex = 2*stages.count
        a.endOfEncoderSampleIndex = 2*stages.count+1
        stages.append([])
    }
    func add(_ name: String) {
        let i = stages.count-1
        if !stages[i].contains(name) { stages[i].append(name) }
    }
    func report() {
        let data = try! counter.resolveCounterRange(0..<stages.count*2)!
        let times = data.withUnsafeBytes { Array($0.bindMemory(to: UInt64.self)) }
        precondition(times.count == stages.count*2)
        for (i,names) in stages.enumerated() where !names.isEmpty {
            let a=times[i*2], b=times[i*2+1]
            precondition(a > 0 && b >= a && b != UInt64.max)
            print("interval",i,a,b,names.joined(separator:","))
        }
    }
}
