import Foundation
import Metal
setbuf(stdout, nil)
// usage: binary_archive_probe <cold|archive|use> <metallib> <archive_path> <N>
let args = CommandLine.arguments
let mode = args[1], libPath = args[2], archivePath = args[3], N = Int(args[4])!
let dev = MTLCreateSystemDefaultDevice()!
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
func fn(_ i: Int) -> MTLFunction { guard let f = lib.makeFunction(name: "k\(i)") else { fatalError("no fn k\(i)") }; return f }
func desc(_ i: Int) -> MTLComputePipelineDescriptor { let d = MTLComputePipelineDescriptor(); d.computeFunction = fn(i); return d }
func ms(_ t0: CFAbsoluteTime) -> Double { (CFAbsoluteTimeGetCurrent()-t0)*1000 }
if mode == "cold" {
    let t0 = CFAbsoluteTimeGetCurrent()
    for i in 0..<N {
        _ = try! dev.makeComputePipelineState(descriptor: desc(i), options: [], reflection: nil)
    }
    print(String(format: "ARCHIVE mode=cold N=%d total_ms=%.2f per_ms=%.3f", N, ms(t0), ms(t0)/Double(N)))
} else if mode == "archive" {
    let t0 = CFAbsoluteTimeGetCurrent()
    let ad = MTLBinaryArchiveDescriptor()
    let archive = try! dev.makeBinaryArchive(descriptor: ad)
    for i in 0..<N {
        do { try archive.addComputePipelineFunctions(descriptor: desc(i)) } catch { print("ADD_FAIL \(i) \(error)"); exit(2) }
    }
    let tAdd = ms(t0)
    do { try archive.serialize(to: URL(fileURLWithPath: archivePath)) } catch { print("SER_FAIL \(error)"); exit(3) }
    print(String(format: "ARCHIVE mode=create N=%d add_ms=%.2f total_ms=%.2f", N, tAdd, ms(t0)))
} else if mode == "use" {
    let ad = MTLBinaryArchiveDescriptor(); ad.url = URL(fileURLWithPath: archivePath)
    let t0 = CFAbsoluteTimeGetCurrent()
    let archive: MTLBinaryArchive
    do { archive = try dev.makeBinaryArchive(descriptor: ad) } catch { print("LOAD_ARCHIVE_FAIL \(error)"); exit(3) }
    let tLoad = ms(t0)
    let t1 = CFAbsoluteTimeGetCurrent()
    for i in 0..<N {
        let d = desc(i); d.binaryArchives = [archive]
        _ = try! dev.makeComputePipelineState(descriptor: d, options: [], reflection: nil)
    }
    print(String(format: "ARCHIVE mode=use N=%d load_ms=%.2f pipelines_ms=%.2f per_ms=%.3f", N, tLoad, ms(t1), ms(t1)/Double(N)))
} else { print("unknown mode"); exit(2) }
