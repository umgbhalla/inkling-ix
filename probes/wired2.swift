import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
print("recommendedMaxWorkingSetSize=\(dev.recommendedMaxWorkingSetSize) (\(Double(dev.recommendedMaxWorkingSetSize)/1073741824.0) GiB)")
let chunk = 1024*1024*1024
var bufs: [MTLBuffer] = []
var total = 0
let maxTotal = 58 * chunk
while total < maxTotal {
  guard let b = dev.makeBuffer(length: chunk, options: .storageModeShared) else {
    print("makeBuffer_failed_at=\(total) (\(total/chunk) GiB)")
    break
  }
  // touch every 16KB page to fault it in
  let p = b.contents()
  var off = 0
  while off < chunk { p.storeBytes(of: UInt8(1), toByteOffset: off, as: UInt8.self); off += 16384 }
  bufs.append(b)
  total += chunk
  if total % (4*chunk) == 0 {
    let task = Process(); task.launchPath = "/usr/bin/vm_stat"; let pipe = Pipe(); task.standardOutput = pipe; try? task.run(); task.waitUntilExit()
    let s = String(data: pipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8) ?? ""
    let wired = s.split(separator: "\n").first { $0.contains("Pages wired") }?.trimmingCharacters(in: .whitespaces) ?? ""
    print("allocated=\(total/chunk) GiB currentAllocated=\(Double(dev.currentAllocatedSize)/1073741824.0) GiB \(wired)")
  }
}
print("total_touched_allocated=\(total) bytes = \(total/chunk) GiB")
bufs.removeAll()
