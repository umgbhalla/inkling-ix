// The official safetensors file, mapped once and shared with the GPU without a copy.
import Foundation
import Metal

struct Weights {
    let buffer: MTLBuffer
    private var offsets: [String: Int] = [:]
    private var shapes: [String: [Int]] = [:]
    private let prefix: String

    init(_ path: String, _ device: MTLDevice, prefix: String = "model.llm.") {
        self.prefix = prefix
        let fd = open(path, O_RDONLY)
        precondition(fd >= 0, "cannot open \(path)")
        let size = Int(lseek(fd, 0, SEEK_END)), page = Int(getpagesize())
        let mapped = (size + page - 1) / page * page
        // Keep the immutable checkpoint pages shared when Metal first reads them.
        let base = mmap(nil, mapped, PROT_READ, MAP_SHARED, fd, 0)!
        precondition(base != MAP_FAILED, "mmap failed")
        close(fd)
        // Encoded commands may keep the buffer alive after Weights is gone.
        guard let b = device.makeBuffer(bytesNoCopy: base, length: mapped, options: .storageModeShared,
                                        deallocator: { address, size in munmap(address, size) }) else {
            fatalError("no-copy buffer of \(mapped) bytes refused; device limit \(device.maxBufferLength)")
        }
        buffer = b
        let n = Int(base.load(as: UInt64.self))
        let header = try! JSONSerialization.jsonObject(with: Data(bytes: base + 8, count: n)) as! [String: Any]
        for (name, value) in header {
            guard let t = value as? [String: Any], let o = t["data_offsets"] as? [Int] else { continue }
            offsets[name] = 8 + n + o[0]
            if let shape = t["shape"] as? [Int] { shapes[name] = shape }
        }
    }

    /// Byte offset of a tensor, named without the prefix.
    subscript(_ name: String) -> Int {
        guard let o = offsets[prefix + name] else { fatalError("no tensor \(name)") }
        return o
    }

    func shape(_ name: String) -> [Int]? { shapes[prefix + name] }
}
