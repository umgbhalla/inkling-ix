import Foundation
import Metal

guard let dev = MTLCreateSystemDefaultDevice() else {
    print("no Metal device")
    exit(1)
}
print("device: \(dev.name)")
print("registryID: \(dev.registryID)")
print("supportsFamily(.apple7): \(dev.supportsFamily(.apple7)) apple8: \(dev.supportsFamily(.apple8)) apple9: \(dev.supportsFamily(.apple9))")
print("supportsCounterSampling(.atStageBoundary): \(dev.supportsCounterSampling(.atStageBoundary))")
print("supportsCounterSampling(.atDrawBoundary): \(dev.supportsCounterSampling(.atDrawBoundary))")
print("supportsCounterSampling(.atDispatchBoundary): \(dev.supportsCounterSampling(.atDispatchBoundary))")
print("supportsCounterSampling(.atTileDispatchBoundary): \(dev.supportsCounterSampling(.atTileDispatchBoundary))")
print("supportsCounterSampling(.atBlitBoundary): \(dev.supportsCounterSampling(.atBlitBoundary))")
if let sets = dev.counterSets {
    print("counterSets count: \(sets.count)")
    for s in sets {
        print("set: \(s.name)")
        for c in s.counters {
            print("  counter: \(c.name) | \(c.description)")
        }
    }
} else {
    print("counterSets: nil")
}

// Test creating a counter sample buffer for each counter set (allocation only, no GPU work submitted).
if let sets = dev.counterSets {
    for s in sets {
        let desc = MTLCounterSampleBufferDescriptor()
        desc.counterSet = s
        desc.sampleCount = 4
        desc.storageMode = .shared
        desc.label = "ix-probe-\(s.name)"
        do {
            let buf = try dev.makeCounterSampleBuffer(descriptor: desc)
            print("sampleBuffer(\(s.name)): OK size=\(buf.sampleCount)")
        } catch {
            print("sampleBuffer(\(s.name)): FAIL \(error)")
        }
    }
}

// Common counter set constants, whether or not device advertises them.
print("constants: timestamp=\(MTLCommonCounterSet.timestamp) stageUtilization=\(MTLCommonCounterSet.stageUtilization) statistic=\(MTLCommonCounterSet.statistic)")
