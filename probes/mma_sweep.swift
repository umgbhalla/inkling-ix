import Foundation
import Metal
setbuf(stdout, nil)
let dev = MTLCreateSystemDefaultDevice()!
func makePipe(_ ty: String, accum: Int) -> MTLComputePipelineState {
  var decls = "", ops = "", outs = ""
  for i in 0..<accum {
    decls += "  simdgroup_matrix<\(ty), 8, 8> c\(i) = make_filled_simdgroup_matrix<\(ty), 8, 8>(\(ty)(\(i)));\n"
    ops += "    simdgroup_multiply_accumulate(c\(i), a, b, c\(i));\n"
    outs += "  s += float(c\(i).thread_elements()[0]);\n"
  }
  let src = """
  #include <metal_stdlib>
  using namespace metal;
  kernel void k_mma(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    simdgroup_matrix<\(ty), 8, 8> a = make_filled_simdgroup_matrix<\(ty), 8, 8>(\(ty)(1.0));
    simdgroup_matrix<\(ty), 8, 8> b = make_filled_simdgroup_matrix<\(ty), 8, 8>(\(ty)(0.5));
  \(decls)
    for (int i = 0; i < 1024; ++i) {
  \(ops)
    }
    float s = 0;
  \(outs)
    out[gid] = s;
  }
  """
  let opts = MTLCompileOptions(); opts.languageVersion = .version4_0
  let lib = try! dev.makeLibrary(source: src, options: opts)
  return try! dev.makeComputePipelineState(function: lib.makeFunction(name: "k_mma")!)
}
let q = dev.makeCommandQueue()!
for (ty, accum) in [("half", 8), ("half", 16), ("float", 8), ("float", 16)] {
  let pipe = makePipe(ty, accum: accum)
  for threads in [16384, 65536, 131072] {
    let tpg = 128
    let outb = dev.makeBuffer(length: threads*4, options: .storageModeShared)!
    func run(_ reps: Int) -> Double {
      let cb = q.makeCommandBuffer()!
      for _ in 0..<reps {
        let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipe); e.setBuffer(outb, offset:0, index:0)
        e.dispatchThreadgroups(MTLSize(width: threads/tpg, height:1, depth:1), threadsPerThreadgroup: MTLSize(width:tpg, height:1, depth:1))
        e.endEncoding()
      }
      cb.commit(); cb.waitUntilCompleted(); return cb.gpuEndTime - cb.gpuStartTime
    }
    _ = run(1)
    let reps = 10
    var ts: [Double] = []
    for _ in 0..<3 { ts.append(run(reps)) }
    let secs = ts.sorted()[1]
    let flops = Double(threads/32) * Double(accum) * 1024.0 * 1024.0 * Double(reps)
    print(String(format: "%@ accum=%d threads=%d TFLOPS=%.2f", ty, accum, threads, flops/secs/1e12))
  }
}
