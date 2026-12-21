// Feed the same chronological window to attention_all at different ring offsets.
// Run via ixprobe --lease gpu with the path to the production metallib.
import Foundation
import Metal

let device = MTLCreateSystemDefaultDevice()!
let queue = device.makeCommandQueue()!
let ring = 1024 + KVLayout.chunk

func check(_ passed: Bool, _ message: String) {
    if !passed {
        print(message)
        exit(1)
    }
}

func buffer(_ bytes: Int) -> MTLBuffer {
    let b = device.makeBuffer(length: bytes, options: .storageModeShared)!
    memset(b.contents(), 0, bytes)
    return b
}

func run(_ pos: Int, global: Bool = false, using pipe: MTLComputePipelineState) -> Data {
    let first = global ? 0 : pos - 1023
    let cap = pos + 1
    func slot(_ t: Int) -> Int { global ? t : t % ring }

    // Run query head zero. Pad the backing store so a missed wrap hits a sentinel.
    var buffers = (0..<20).map { _ in buffer(4 * 2304 * 4) }
    buffers[19] = buffer(cap * MemoryLayout<Float>.stride)
    for index in [8, 9] {
        let cache = buffer(cap * 2048)
        buffers[index] = cache
        memset(cache.contents(), 0x3f, cache.length)
        for t in first..<pos {
            let p = cache.contents() + slot(t) * 2048
            let period = index == 8 ? 61 : 73
            let value = Float((t - first) % period - 28) / 128
            let bits = UInt16(value.bitPattern >> 16)
            for c in 0..<128 { p.storeBytes(of: bits, toByteOffset: c * 2, as: UInt16.self) }
        }
    }
    // Nonzero Q, scale and gate. The new K and V are both zero.
    for index in [10, 12, 16] { memset(buffers[index].contents(), 0x3f, buffers[index].length) }
    var args = (UInt32(pos), UInt32(first), UInt32(cap), UInt32(global ? 1 : 0), Float(global ? 1 : 0))
    let cb = queue.makeCommandBuffer()!
    let enc = cb.makeComputeCommandEncoder()!
    enc.setComputePipelineState(pipe)
    for (i, b) in buffers.enumerated() { enc.setBuffer(b, offset: 0, index: i) }
    enc.setBytes(&args, length: MemoryLayout.size(ofValue: args), index: 20)
    enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                             threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    enc.endEncoding()
    cb.commit()
    cb.waitUntilCompleted()
    check(cb.status == .completed, "attention dispatch failed")
    for index in [8, 9] {
        let cache = buffers[index].contents()
        check(Data(bytes: cache + slot(pos) * 2048, count: 256) == Data(count: 256),
              "wrong KV write in buffer \(index) at position \(pos)")
        if global { check(cache.load(as: UInt16.self) != 0, "global history was overwritten") }
    }
    let scores = Data(bytes: buffers[19].contents(), count: (cap - first) * 4)
    let output = Data(bytes: buffers[17].contents(), count: 128 * 4)
    check(output != Data(count: output.count), "attention did not produce a value")
    return scores + output
}

@main
struct CheckKVRing {
    static func main() throws {
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let library = try device.makeLibrary(URL: url)
        let pipe = try device.makeComputePipelineState(function: library.makeFunction(name: "attention_all")!)
        let linear = run(1023, using: pipe)
        let positions = [1024, 1025, 1055, 1056, 1057, 1151, 1152, 1153, 1735,
                         2047, 2048, 2049, 2111, 2112, 2303, 2304, 4096]
        let edges = [ring - 1, ring, ring + 1, 2 * ring - 1, 2 * ring, 2 * ring + 1]
        for pos in Set(positions + edges).sorted() {
            check(run(pos, using: pipe) == linear, "local attention changed at position \(pos)")
        }
        // The same absolute position must retain global history when a local visit would overwrite row zero.
        for pos in Set([2048, 2 * ring]) { _ = run(pos, global: true, using: pipe) }
        print("Local rotations matched with \(ring) rows [M]. Global history retained.")
    }
}
