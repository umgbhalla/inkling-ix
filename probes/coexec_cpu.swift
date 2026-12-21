import Foundation
import Metal
import Darwin
setbuf(stdout, nil)
// CPU STREAM-like read bandwidth and co-exec with GPU
let sz = 512*1024*1024
let n = sz/8 // double words? use Float
let nF = sz/4
let buf = UnsafeMutablePointer<Float>.allocate(capacity: nF)
for i in 0..<nF { buf[i] = Float(i % 97) }
let threads = 12
let iters = 20_000_000
func cpuRead() -> Double {
  let t0 = CFAbsoluteTimeGetCurrent()
  let group = DispatchGroup()
  let q = DispatchQueue.global(qos: .userInitiated)
  let chunk = nF / threads
  for t in 0..<threads {
    group.enter()
    q.async {
      var sum: Float = 0
      let base = t * chunk
      var i = 0
      while i < iters { sum += buf[base + (i % chunk)]; i += 1 }
      if sum == 12345.678 { print("") }
      group.leave()
    }
  }
  group.wait()
  return CFAbsoluteTimeGetCurrent() - t0
}
let t = cpuRead()
let bytes = Double(threads) * Double(iters) * 4.0
print(String(format: "cpu_12thread_read GBps=%.1f time=%.3f", bytes/t/1e9, t))
