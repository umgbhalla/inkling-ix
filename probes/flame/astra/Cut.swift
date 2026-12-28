// A compute encoder that can leave out kernels, or stop after a number of stages, without extra encoders or timestamps.
import Metal

final class Cut {
    static var skip: Set<String> = []       // kernel names, or kernel:matrix
    static var variant: Set<String> = []    // candidate schedules that are on, see variants.py
    static func on(_ name: String) -> Bool { variant.contains(name) }
    static var limit = Int.max              // stages to keep
    static var log: [(stage: Int, name: String, groups: Int)]? = nil

    let real: MTLComputeCommandEncoder
    private var kernel = "", stage = 0, filled = false
    var matrix = ""
    init(_ real: MTLComputeCommandEncoder) { self.real = real }

    func start(_ name: String) { kernel = name }
    private func live(_ groups: Int) -> Bool {
        let name = matrix.isEmpty ? kernel : kernel + ":" + matrix
        matrix = ""
        Cut.log?.append((stage, name, groups))
        let on = stage < Cut.limit && !Cut.skip.contains(kernel) && !Cut.skip.contains(name)
        if on { filled = true }
        return on
    }
    func setComputePipelineState(_ p: MTLComputePipelineState) { real.setComputePipelineState(p) }
    func setBuffer(_ b: MTLBuffer?, offset: Int, index: Int) { real.setBuffer(b, offset: offset, index: index) }
    func setBufferOffset(_ o: Int, index: Int) { real.setBufferOffset(o, index: index) }
    func setBytes(_ p: UnsafeRawPointer, length: Int, index: Int) { real.setBytes(p, length: length, index: index) }
    func dispatchThreadgroups(_ g: MTLSize, threadsPerThreadgroup t: MTLSize) {
        if live(g.width * g.height * g.depth) { real.dispatchThreadgroups(g, threadsPerThreadgroup: t) }
    }
    func dispatchThreads(_ n: MTLSize, threadsPerThreadgroup t: MTLSize) {
        if live((n.width + t.width - 1) / t.width * n.height) { real.dispatchThreads(n, threadsPerThreadgroup: t) }
    }
    func dispatchThreadgroups(indirectBuffer b: MTLBuffer, indirectBufferOffset o: Int, threadsPerThreadgroup t: MTLSize) {
        if live(-1) { real.dispatchThreadgroups(indirectBuffer: b, indirectBufferOffset: o, threadsPerThreadgroup: t) }
    }
    /// A stage that lost all its kernels loses its barrier too.
    func memoryBarrier(scope: MTLBarrierScope) {
        stage += 1
        if filled { real.memoryBarrier(scope: scope) }
        filled = false
    }
    func endEncoding() { real.endEncoding() }
}
