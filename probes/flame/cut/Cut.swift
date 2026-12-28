// A compute encoder that can leave out kernels, or stop after a number of stages, without extra encoders or timestamps.
import Metal

final class Cut {
    static var skip: Set<String> = []       // kernel names, or kernel:matrix
    static var variant: Set<String> = []    // candidate schedules that are on, see variants.py
    static func on(_ name: String) -> Bool { variant.contains(name) }
    static var limit = Int.max              // stages to keep
    static var log: [(stage: Int, name: String, groups: Int, pipeline: ObjectIdentifier)]? = nil
    static var pairing = false
    static var numerical = false
    static func enabled(_ name: String) -> Bool { !pairing || on(name) }

    let real: MTLComputeCommandEncoder
    private var kernel = "", stage = 0, filled = false
    private var pipeline: ObjectIdentifier?
    var matrix = ""
    init(_ real: MTLComputeCommandEncoder) { self.real = real }

    func start(_ name: String) { kernel = name }
    private func live(_ groups: Int) -> Bool {
        let name = matrix.isEmpty ? kernel : kernel + ":" + matrix
        matrix = ""
        let on = stage < Cut.limit && !Cut.skip.contains(kernel) && !Cut.skip.contains(name)
        if on {
            Cut.log?.append((stage, name, groups, pipeline!))
            filled = true
        }
        return on
    }
    func setComputePipelineState(_ p: MTLComputePipelineState) {
        if Cut.log != nil { pipeline = ObjectIdentifier(p) }
        real.setComputePipelineState(p)
    }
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

    // Leaving a kernel out changes which experts the tokens pick and how many rows the head gathers, and so the cost of the
    // indirect dispatches. So the full step records those choices with their grids, and later steps of both arms write them
    // back right after the kernel that makes them.
    enum Freeze: UInt32 { case off, record, replay }
    static var freeze = Freeze.off
    private static let room = 4096, slots = 48 + 8  // words per slot; one slot per visit, then one per head
    private static var saved: MTLBuffer?, copy: MTLComputePipelineState?
    /// Each part: where it starts, its words, and the distance in words between runs of eight.
    func pin(_ parts: [(ref: (MTLBuffer, Int), words: Int, stride: Int)], slot: Int) {
        guard Cut.freeze != .off else { return }
        precondition(slot < Cut.slots && parts.map(\.words).reduce(0, +) <= Cut.room)
        if Cut.copy == nil {
            let source = """
            kernel void copy(device uint *live [[buffer(0)]], device uint *saved [[buffer(1)]], constant uint2 &a [[buffer(2)]],
                             uint i [[thread_position_in_grid]]) {
                uint at = i / 8 * a.x + i % 8;
                if (a.y == 1) saved[i] = live[at]; else live[at] = saved[i];
            }
            """
            let lib = try! real.device.makeLibrary(source: "#include <metal_stdlib>\nusing namespace metal;\n" + source, options: nil)
            Cut.copy = try! real.device.makeComputePipelineState(function: lib.makeFunction(name: "copy")!)
            Cut.saved = real.device.makeBuffer(length: Cut.slots * Cut.room * 4, options: .storageModeShared)
        }
        real.memoryBarrier(scope: .buffers)
        real.setComputePipelineState(Cut.copy!)
        var at = slot * Cut.room * 4
        for p in parts {
            real.setBuffer(p.ref.0, offset: p.ref.1, index: 0)
            real.setBuffer(Cut.saved!, offset: at, index: 1)
            var a = SIMD2(UInt32(p.stride), Cut.freeze.rawValue)
            real.setBytes(&a, length: 8, index: 2)
            real.dispatchThreads(MTLSize(width: p.words, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            at += p.words * 4
        }
        filled = true
    }
    /// The first words of a slot, once a recording step is done.
    static func recorded(_ slot: Int, _ words: Int) -> [UInt32] {
        (0..<words).map { saved!.contents().load(fromByteOffset: (slot * room + $0) * 4, as: UInt32.self) }
    }
}
