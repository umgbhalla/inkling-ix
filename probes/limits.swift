import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) { out[gid] = 1.0f; }
"""
let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
let lib = try! dev.makeLibrary(source: src, options: opts)
let pipe = try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
print("maxTotalThreadsPerThreadgroup=\(pipe.maxTotalThreadsPerThreadgroup)")
print("threadExecutionWidth=\(pipe.threadExecutionWidth)")
print("staticThreadgroupMemoryLength=\(pipe.staticThreadgroupMemoryLength)")
print("maxThreadgroupMemoryLength=\(dev.maxThreadgroupMemoryLength)")
print("maxThreadsPerThreadgroup=\(dev.maxThreadsPerThreadgroup)")
print("supportsDynamicLibraries=\(dev.supportsDynamicLibraries)")
print("supportsFunctionPointers=\(dev.supportsFunctionPointers)")
print("supportsQueryTextureLOD=\(dev.supportsQueryTextureLOD)")
print("maxBufferLength=\(dev.maxBufferLength)")
print("maxArgumentBufferSamplerCount=\(dev.maxArgumentBufferSamplerCount)")
print("argumentBuffersSupport=\(dev.argumentBuffersSupport.rawValue)")
print("recommendedMaxWorkingSetSize=\(dev.recommendedMaxWorkingSetSize)")
print("location=\(dev.location.rawValue) headless=\(dev.isHeadless) removable=\(dev.isRemovable) lowPower=\(dev.isLowPower)")
