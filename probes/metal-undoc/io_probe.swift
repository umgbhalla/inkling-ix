import Foundation
import Metal
setbuf(stdout, nil)
let props = ProcessInfo.processInfo.environment["IX_SCRATCH"] ?? NSTemporaryDirectory()
let path = (props as NSString).appendingPathComponent("io_probe.bin")
let MB = 128
let chunk = 8 * 1024 * 1024
let total = MB * 1024 * 1024
let fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0o600)
var buf = [UInt8](repeating: 7, count: 1024*1024)
for _ in 0..<MB { _ = buf.withUnsafeBytes { write(fd, $0.baseAddress!, 1024*1024) } }
close(fd)
let dev = MTLCreateSystemDefaultDevice()!
// POSIX read + copy baseline
let t0 = CFAbsoluteTimeGetCurrent()
let d = try! Data(contentsOf: URL(fileURLWithPath: path))
let outb = dev.makeBuffer(length: total, options: .storageModeShared)!
d.withUnsafeBytes { memcpy(outb.contents(), $0.baseAddress!, total) }
let tPosix = CFAbsoluteTimeGetCurrent() - t0
print(String(format: "IO posix_read_copy MB=%d ms=%.2f GBps=%.2f", MB, tPosix*1000, Double(total)/tPosix/1e9))
// MTLIO batched load
let desc = MTLIOCommandQueueDescriptor()
desc.maxCommandBufferCount = 4; desc.maxCommandsInFlight = 16; desc.priority = .normal; desc.type = .concurrent
let q = try! dev.makeIOCommandQueue(descriptor: desc)
let handle = try! dev.makeIOHandle(url: URL(fileURLWithPath: path))
let nchunks = total / chunk
var bufs: [MTLBuffer] = []
for _ in 0..<nchunks { bufs.append(dev.makeBuffer(length: chunk, options: .storageModeShared)!) }
func runIO() -> Double {
  let cmd = q.makeCommandBuffer()
  for i in 0..<nchunks { cmd.load(bufs[i], offset: 0, size: chunk, sourceHandle: handle, sourceHandleOffset: i*chunk) }
  let t0 = CFAbsoluteTimeGetCurrent()
  cmd.commit(); cmd.waitUntilCompleted()
  return CFAbsoluteTimeGetCurrent() - t0
}
_ = runIO()
var ts: [Double] = []
for _ in 0..<5 { ts.append(runIO()) }
let med = ts.sorted()[2]
print(String(format: "IO mtlio_batched MB=%d chunks=%d ms=%.2f GBps=%.2f", MB, nchunks, med*1000, Double(total)/med/1e9))
try? FileManager.default.removeItem(atPath: path)
