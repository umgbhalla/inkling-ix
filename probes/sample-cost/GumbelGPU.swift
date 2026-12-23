import Foundation
import Metal

@main enum GumbelGPU {
    static func die(_ s: String) -> Never { print("ERR", s); exit(1) }
    static func main() {
        let env = ProcessInfo.processInfo.environment
        precondition(env["IX_RUN"] == "1" && env["IX_SCRATCH"] != nil, "run through ixprobe")
        let a = CommandLine.arguments
        guard a.count == 8 else { die("gumbel-gpu LIB WORDS_IN WORDS_OUT TRIPLES_IN TRIPLES_OUT HASH_OUT HASHWORDS_OUT") }
        let libPath = a[1]
        let wordIn = try! Data(contentsOf: URL(fileURLWithPath: a[2]))
        let tripleIn = try! Data(contentsOf: URL(fileURLWithPath: a[4]))
        guard wordIn.count % 8 == 0, tripleIn.count % 16 == 0 else { die("bad input size") }
        let nw = wordIn.count / 8, nt = tripleIn.count / 16
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else { die("no Metal") }
        let lib = try! device.makeLibrary(URL: URL(fileURLWithPath: libPath))
        guard let fw = lib.makeFunction(name: "gumbel_words_kernel"),
              let fh = lib.makeFunction(name: "gumbel_hash_kernel"),
              let fn = lib.makeFunction(name: "gumbel_noise_kernel") else { die("missing kernel") }
        let pw = try! device.makeComputePipelineState(function: fw)
        let ph = try! device.makeComputePipelineState(function: fh)
        let pn = try! device.makeComputePipelineState(function: fn)
        let wbuf = device.makeBuffer(length: max(16, wordIn.count), options: .storageModeShared)!
        wordIn.withUnsafeBytes { _ = memcpy(wbuf.contents(), $0.baseAddress!, wordIn.count) }
        let kbuf = device.makeBuffer(length: max(16, tripleIn.count), options: .storageModeShared)!
        tripleIn.withUnsafeBytes { _ = memcpy(kbuf.contents(), $0.baseAddress!, tripleIn.count) }
        let ow = device.makeBuffer(length: max(16, nw * 4), options: .storageModeShared)!
        let ohash = device.makeBuffer(length: max(16, nt * 8), options: .storageModeShared)!
        let ohw = device.makeBuffer(length: max(16, nt * 4), options: .storageModeShared)!
        let ot = device.makeBuffer(length: max(16, nt * 4), options: .storageModeShared)!
        let cb = queue.makeCommandBuffer()!
        if nw > 0 {
            let e = cb.makeComputeCommandEncoder()!
            e.setComputePipelineState(pw); e.setBuffer(wbuf, offset: 0, index: 0); e.setBuffer(ow, offset: 0, index: 1)
            e.dispatchThreads(MTLSize(width: nw, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e.endEncoding()
        }
        if nt > 0 {
            let e1 = cb.makeComputeCommandEncoder()!
            e1.setComputePipelineState(ph); e1.setBuffer(kbuf, offset: 0, index: 0); e1.setBuffer(ohash, offset: 0, index: 1)
            e1.dispatchThreads(MTLSize(width: nt, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e1.endEncoding()
            let e2 = cb.makeComputeCommandEncoder()!
            e2.setComputePipelineState(pn); e2.setBuffer(kbuf, offset: 0, index: 0); e2.setBuffer(ot, offset: 0, index: 1)
            e2.dispatchThreads(MTLSize(width: nt, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e2.endEncoding()
            let e3 = cb.makeComputeCommandEncoder()!
            e3.setComputePipelineState(pw); e3.setBuffer(ohash, offset: 0, index: 0); e3.setBuffer(ohw, offset: 0, index: 1)
            e3.dispatchThreads(MTLSize(width: nt, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            e3.endEncoding()
        }
        cb.commit(); cb.waitUntilCompleted()
        if let err = cb.error { die("GPU: \(err)") }
        try! Data(bytes: ow.contents(), count: nw * 4).write(to: URL(fileURLWithPath: a[3]))
        try! Data(bytes: ot.contents(), count: nt * 4).write(to: URL(fileURLWithPath: a[5]))
        try! Data(bytes: ohash.contents(), count: nt * 8).write(to: URL(fileURLWithPath: a[6]))
        try! Data(bytes: ohw.contents(), count: nt * 4).write(to: URL(fileURLWithPath: a[7]))
        print("GPU_DONE words=\(nw) triples=\(nt)")
    }
}
