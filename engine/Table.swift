// The optional 12-bit dense weights, built and checked by build_packed.py. Without them the engine reads the original weights.
// Receipt and independent files must come from a trusted, immutable local installation.
// Changing an identity invalidates the optional table until it is prepared again.
import Foundation
import Metal

struct DenseTable {
    // Versions distinguish incompatible byte layouts even if the files are moved.
    enum Format: Int {
        case rows = 1, lanes = 2
        var directory: String { self == .rows ? "packed" : "lanes" }
        var alignment: Int { self == .rows ? 2 : 16 }
    }

    struct Matrix: Decodable {
        let name: String
        let rows, cols, packed, compact, map: Int
    }

    private struct Receipt: Decodable {
        let version: Int
        let files: [String:[Int64]]
        let matrices: [Matrix]
    }

    let compact, map: MTLBuffer
    let matrices: [String:Matrix]

    fileprivate static func stamp(_ fd: Int32) -> [Int64]? {
        var s = stat()
        guard fd >= 0, fstat(fd, &s) == 0, (s.st_mode & S_IFMT) == S_IFREG else { return nil }
        return [Int64(s.st_dev), Int64(bitPattern: s.st_ino), s.st_size,
                Int64(s.st_mtimespec.tv_sec), Int64(s.st_mtimespec.tv_nsec),
                Int64(s.st_ctimespec.tv_sec), Int64(s.st_ctimespec.tv_nsec)]
    }

    private static func matches(_ fd: Int32, _ stamp: [Int64]?) -> Bool {
        stamp != nil && self.stamp(fd) == stamp
    }

    fileprivate static func buffer(_ fd: Int32, bytes: Int, gpu: MTLDevice) -> MTLBuffer? {
        let page = Int(getpagesize())
        let length = (bytes + page - 1) / page * page
        guard let ptr = mmap(nil, length, PROT_READ, MAP_SHARED, fd, 0), ptr != MAP_FAILED else { return nil }
        let result = gpu.makeBuffer(bytesNoCopy: ptr, length: length, options: .storageModeShared,
                                    deallocator: { p, n in munmap(p,n) })
        if result == nil { munmap(ptr,length) }
        return result
    }

    // Only during engine creation. No hashing or validation in the token loop.
    init?(library: String, model: String, original: Weights, device: MTLDevice, format: Format = .rows) {
        let dir = URL(fileURLWithPath: library).deletingLastPathComponent().appendingPathComponent(format.directory)
        guard let raw = try? Data(contentsOf: dir.appendingPathComponent("ready.json")),
              let ready = try? JSONDecoder().decode(Receipt.self, from: raw),
              ready.version == format.rawValue, ready.matrices.count == 144 else { return nil }
        let source = open(model,O_RDONLY)
        let layout = open(dir.appendingPathComponent("layout").path,O_RDONLY)
        let weights = open(dir.appendingPathComponent("weights").path,O_RDONLY)
        let indices = open(dir.appendingPathComponent("map").path,O_RDONLY)
        defer { for fd in [source,layout,weights,indices] where fd >= 0 { close(fd) } }
        guard Self.matches(source,ready.files["model"]), Self.matches(layout,ready.files["layout"]),
              Self.matches(weights,ready.files["weights"]), Self.matches(indices,ready.files["map"]) else { return nil }
        var entries = [String:Matrix]()
        var byteOffset = 0, rowOffset = 0
        for m in ready.matrices {
            guard (1...3072).contains(m.rows), m.rows.isMultiple(of: format.alignment),
                  (1...3072).contains(m.cols), m.cols.isMultiple(of: 16),
                  original.shape(m.name) == [m.rows,m.cols], entries[m.name] == nil,
                  (0...m.rows).contains(m.packed), m.packed.isMultiple(of: format.alignment),
                  m.map == rowOffset, m.compact == byteOffset else { return nil }
            entries[m.name] = m
            rowOffset += 8 * m.rows
            byteOffset += (2 * m.rows - m.packed / 2) * m.cols
        }
        guard Int64(rowOffset) == ready.files["map"]?[2],
              Int64(byteOffset) == ready.files["weights"]?[2],
              let order = Self.buffer(indices,bytes:rowOffset,gpu:device),
              let data = Self.buffer(weights,bytes:byteOffset,gpu:device) else { return nil }
        matrices = entries
        compact = data
        map = order
    }
}

// Layer 0 attends from the token embedding alone, so its six projections depend only on the token id. This table holds them
// for every id, rounded as the engine rounds them: 3.4 GB, written by `ix first`. Without it the engine computes them.
struct FirstLayer {
    static let cols = 3072 + 1024 + 1024 + 384 + 3072 + 24  // q, k, v, position, gate, sink
    static let gate = 5504..<8576
    let buffer: MTLBuffer
    private struct Receipt: Codable { let model, table: [Int64] }

    init?(library: String, model: String, device: MTLDevice) {
        let dir = URL(fileURLWithPath: library).deletingLastPathComponent().appendingPathComponent("first")
        guard let raw = try? Data(contentsOf: dir.appendingPathComponent("ready.json")),
              let ready = try? JSONDecoder().decode(Receipt.self, from: raw) else { return nil }
        let source = open(model, O_RDONLY), table = open(dir.appendingPathComponent("table").path, O_RDONLY)
        defer { for fd in [source, table] where fd >= 0 { close(fd) } }
        guard DenseTable.stamp(source) == ready.model, DenseTable.stamp(table) == ready.table,
              ready.table[2] == Int64(VOCAB * Self.cols * 2),
              let b = DenseTable.buffer(table, bytes: VOCAB * Self.cols * 2, gpu: device) else { return nil }
        buffer = b
    }

    /// `rows` gives the values of up to 512 ids at a time.
    static func write(model: String, to dir: URL, rows: (Range<Int>) -> [UnsafeBufferPointer<Float>]) {
        try! FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try? FileManager.default.removeItem(at: dir.appendingPathComponent("ready.json"))
        let path = dir.appendingPathComponent("table").path, source = open(model, O_RDONLY)
        unlink(path)  // a running engine keeps the old file it has mapped
        let table = open(path, O_RDWR | O_CREAT, 0o644)
        precondition(source >= 0 && table >= 0)
        for first in stride(from: 0, to: VOCAB, by: 512) {
            var out = [UInt16]()
            out.reserveCapacity(512 * cols)
            for row in rows(first..<min(first + 512, VOCAB)) {
                for x in row {
                    precondition(x.bitPattern & 0xffff == 0)  // already rounded to bf16
                    out.append(UInt16(x.bitPattern >> 16))
                }
            }
            out.withUnsafeBytes { precondition(Darwin.write(table, $0.baseAddress!, $0.count) == $0.count) }
        }
        fsync(table)
        let receipt = Receipt(model: DenseTable.stamp(source)!, table: DenseTable.stamp(table)!)
        try! JSONEncoder().encode(receipt).write(to: dir.appendingPathComponent("ready.json"))
    }
}
