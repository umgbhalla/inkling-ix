import Foundation
import Metal
setbuf(stdout, nil)
let libPath = CommandLine.arguments[1]
let modelPath = CommandLine.arguments.count > 2 ? CommandLine.arguments[2] : nil
let dev = MTLCreateSystemDefaultDevice()!, q = dev.makeCommandQueue()!
func ms(_ t0: CFAbsoluteTime) -> Double { (CFAbsoluteTimeGetCurrent() - t0) * 1000.0 }
var t0 = CFAbsoluteTimeGetCurrent()
let lib = try! dev.makeLibrary(URL: URL(fileURLWithPath: libPath))
let tLib = ms(t0)
let names = lib.functionNames
var pipes: [String: MTLComputePipelineState] = [:]
var times: [(String, Double)] = []
t0 = CFAbsoluteTimeGetCurrent()
for n in names {
  let a = CFAbsoluteTimeGetCurrent()
  pipes[n] = try! dev.makeComputePipelineState(function: lib.makeFunction(name: n)!)
  times.append((n, ms(a)))
}
let tPipes = ms(t0)
let sorted = times.sorted { $0.1 > $1.1 }
print(String(format: "LIBRARY_MS %.2f PIPELINES_MS %.2f count=%d max=%@ %.2f min=%@ %.3f", tLib, tPipes, names.count, sorted.first?.0 ?? "", sorted.first?.1 ?? 0, sorted.last?.0 ?? "", sorted.last?.1 ?? 0))
print("SLOWEST " + sorted.prefix(8).map { String(format: "%@:%.2f", $0.0, $0.1) }.joined(separator: " "))
// first dispatch vs second, trivial embed kernel
if let p = pipes["embed"] {
  let tab = dev.makeBuffer(length: 200058 * 2, options: .storageModeShared)!
  let tok = dev.makeBuffer(length: 4, options: .storageModeShared)!
  let out = dev.makeBuffer(length: 2304 * 4, options: .storageModeShared)!
  memset(tab.contents(), 0, tab.length); memset(tok.contents(), 0, tok.length)
  func one() -> Double {
    let a = CFAbsoluteTimeGetCurrent()
    let cb = q.makeCommandBuffer()!, e = cb.makeComputeCommandEncoder()!
    e.setComputePipelineState(p); e.setBuffer(tab, offset: 0, index: 0); e.setBuffer(tok, offset: 0, index: 1); e.setBuffer(out, offset: 0, index: 2)
    e.dispatchThreads(MTLSize(width: 2304, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    return ms(a)
  }
  let first = one(), second = one()
  print(String(format: "FIRST_DISPATCH_MS %.2f SECOND_DISPATCH_MS %.2f", first, second))
}
if let mp = modelPath {
  var st = stat(); stat(mp, &st)
  t0 = CFAbsoluteTimeGetCurrent()
  let fd = open(mp, O_RDONLY)
  let size = Int(st.st_size)
  let ptr = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0)
  let tMap = ms(t0)
  var sink: UInt64 = 0
  t0 = CFAbsoluteTimeGetCurrent()
  if ptr != MAP_FAILED {
    let b = ptr!.assumingMemoryBound(to: UInt8.self)
    let pages = 256
    for i in 0..<pages { let off = Int((Double(i) + 0.5) / Double(pages) * Double(size - 4096)); sink &+= UInt64(b[off]) }
  }
  let tSample = ms(t0)
  let mapped = (size + 16384 - 1) / 16384 * 16384
  t0 = CFAbsoluteTimeGetCurrent()
  let mb = dev.makeBuffer(bytesNoCopy: ptr!, length: mapped, options: .storageModeShared, deallocator: { a, l in munmap(a, l) })
  let tBuf = ms(t0)
  print(String(format: "MODEL_MMAP_MS %.2f MODEL_SIZE_GB %.2f SAMPLE_256_PAGES_MS %.3f MAKEBUFFER_NOCOPY_MS %.2f ok=%d", tMap, Double(size) / 1e9, tSample, tBuf, mb != nil ? 1 : 0))
  withExtendedLifetime(mb) {}
  close(fd)
}
