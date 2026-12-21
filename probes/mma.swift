import Foundation
import Metal

let dev = MTLCreateSystemDefaultDevice()!
func tryType(_ name: String, _ ty: String, outTy: String, accum: Int) {
  var decls = ""
  var ops = ""
  for i in 0..<accum {
    decls += "  simdgroup_matrix<\(ty), 8, 8> c\(i) = make_filled_simdgroup_matrix<\(ty), 8, 8>(\(ty)(\(i)));\n"
    ops += "    simdgroup_multiply_accumulate(c\(i), a, b, c\(i));\n"
  }
  var outs = "  float s = 0;\n"
  for i in 0..<accum { outs += "  s += float(c\(i).thread_elements()[0]);\n" }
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
  \(outs)
    out[gid] = s;
  }
  """
  let opts = MTLCompileOptions()
  opts.languageVersion = .version4_0
  do {
    let lib = try dev.makeLibrary(source: src, options: opts)
    let fn = lib.makeFunction(name: "k_mma")!
    let pipe = try dev.makeComputePipelineState(function: fn)
    let q = dev.makeCommandQueue()!
    let tpg = 128
    let threads = 65536
    let groups = threads / tpg
    let outb = dev.makeBuffer(length: threads * 4, options: .storageModeShared)!
    func run(_ reps: Int) -> Double {
      let cb = q.makeCommandBuffer()!
      for _ in 0..<reps {
        let e = cb.makeComputeCommandEncoder()!
        e.setComputePipelineState(pipe)
        e.setBuffer(outb, offset: 0, index: 0)
        e.dispatchThreadgroups(MTLSize(width: groups, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: tpg, height: 1, depth: 1))
        e.endEncoding()
      }
      cb.commit(); cb.waitUntilCompleted()
      return cb.gpuEndTime - cb.gpuStartTime
    }
    _ = run(2)
    var ts: [Double] = []
    let reps = 30
    for _ in 0..<5 { ts.append(run(reps)) }
    let secs = ts.sorted()[2]
    let simdgroups = Double(threads / 32)
    let flops = simdgroups * Double(accum) * 1024.0 * 1024.0 * Double(reps)
    print("\(name) accum=\(accum): time=\(String(format: "%.2f", secs*1000))ms TFLOPS=\(String(format: "%.2f", flops/secs/1e12))")
  } catch {
    print("\(name): FAIL \(String(describing: error).prefix(300))")
  }
}
for acc in [1, 4, 8] {
  tryType("half", "half", outTy: "float", accum: acc)
  tryType("float", "float", outTy: "float", accum: acc)
}
