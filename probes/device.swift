import Foundation
import Metal
let devs = MTLCopyAllDevices()
print("device_count=\(devs.count)")
for d in devs {
  print("name=\(d.name)")
  print("registryID=\(d.registryID)")
  print("hasUnifiedMemory=\(d.hasUnifiedMemory)")
  print("recommendedMaxWorkingSetSize=\(d.recommendedMaxWorkingSetSize)")
  print("currentAllocatedSize=\(d.currentAllocatedSize)")
  print("maxBufferLength=\(d.maxBufferLength)")
  print("maxThreadgroupMemoryLength=\(d.maxThreadgroupMemoryLength)")
  print("maxThreadsPerThreadgroup=\(d.maxThreadsPerThreadgroup)")
  print("argumentBuffersSupport=\(d.argumentBuffersSupport.rawValue)")
  print("readWriteTextureSupport=\(d.readWriteTextureSupport.rawValue)")
  print("supportsFamily apple7=\(d.supportsFamily(.apple7)) apple8=\(d.supportsFamily(.apple8)) apple9=\(d.supportsFamily(.apple9)) mac2=\(d.supportsFamily(.mac2)) metal3=\(d.supportsFamily(.metal3)) metal4=\(d.supportsFamily(.metal4))")
  print("supports32BitFloatFiltering=\(d.supports32BitFloatFiltering) supports32BitMSAA=\(d.supports32BitMSAA) supportsBCTextureCompression=\(d.supportsBCTextureCompression)")
  print("counterSets=\(d.counterSets?.map{$0.name} ?? [])")
  for cs in d.counterSets ?? [] {
    print("  counterSet \(cs.name): \(cs.counters.map{$0.name})")
  }
  print("respondsToSelector(MTL4CommandQueue)=\(d.responds(to: Selector(("newCommandQueueWithDescriptor:"))))")
  if let p = d as? NSObject {
    for sel in ["newCommandQueueWithDescriptor:", "newResidencySetWithDescriptor:error:", "newArgumentTableWithDescriptor:error:", "newTensorWithDescriptor:error:", "newCompilerWithDescriptor:error:"] {
      print("  sel \(sel) = \(p.responds(to: Selector((sel))))")
    }
  }
}
