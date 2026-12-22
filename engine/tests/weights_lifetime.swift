// Compile alongside Weights.swift. Run via ixprobe --lease gpu.
// A synthetic checkpoint lets this test inspect the mapping without loading a model.
import Foundation
import Metal

@main
struct CheckWeights {
    static func main() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let header = Data(#"{"model.llm.sample":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}"#.utf8)
        var length = UInt64(header.count).littleEndian
        var data = withUnsafeBytes(of: &length) { Data($0) }
        data.append(header)
        data.append(91)
        try data.write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }

        let device = MTLCreateSystemDefaultDevice()!
        autoreleasepool {
            let raw = Weights(file.path, device, prefix: "")
            precondition(raw["model.llm.sample"] == data.count - 1)
            precondition(raw.shape("model.llm.sample") == [1] && raw.shape("sample") == nil)
            let nested = Weights(file.path, device, prefix: "model.")
            precondition(nested["llm.sample"] == data.count - 1)
            precondition(nested.shape("llm.sample") == [1] && nested.shape("sample") == nil)
            let missing = Weights(file.path, device, prefix: "other.")
            precondition(missing.shape("sample") == nil && missing.shape("model.llm.sample") == nil)
        }

        var retained = 0
        for _ in 0..<12 {
            var address: UnsafeMutableRawPointer!
            autoreleasepool {
                let buffer: MTLBuffer = autoreleasepool {
                    let w = Weights(file.path, device)
                    precondition(w.shape("sample") == [1] && w["sample"] == data.count - 1)
                    return w.buffer
                }
                withExtendedLifetime(buffer) {
                    address = buffer.contents()
                    precondition(msync(address, 1, MS_ASYNC) == 0)
                    precondition(address.load(fromByteOffset: data.count - 1, as: UInt8.self) == 91)
                }
            }
            // msync reports ENOMEM for an unmapped page. Avoid reading the old pointer.
            if msync(address, 1, MS_ASYNC) == 0 { retained += 1 }
            else { precondition(errno == ENOMEM) }
        }
        print("Mappings still live after release \(retained) [M]")
        if retained != 0 { exit(1) }
    }
}
