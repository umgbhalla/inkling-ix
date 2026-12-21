import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
print("recommendedMaxWorkingSetSize=\(dev.recommendedMaxWorkingSetSize)")
print("currentAllocatedSize=\(dev.currentAllocatedSize)")
print("maxBufferLength=\(dev.maxBufferLength)")
// Allocate in chunks, report until failure or 60GB cap.
var bufs: [MTLBuffer] = []
let chunk = 1024*1024*1024
var total = 0
while total < 60*1024*1024*1024 {
  guard let b = dev.makeBuffer(length: chunk, options: .storageModeShared) else {
    print("makeBuffer_failed_at=\(total) (\(total/1024/1024/1024) GiB)")
    break
  }
  // touch one byte per page to ensure residency? keep lazy first
  bufs.append(b)
  total += chunk
  if total % (4*chunk) == 0 { print("allocated=\(total/1024/1024/1024) GiB currentAllocated=\(dev.currentAllocatedSize)") }
}
print("total_allocated_before_failure=\(total) bytes = \(Double(total)/1073741824.0) GiB count=\(bufs.count)")
bufs.removeAll()
