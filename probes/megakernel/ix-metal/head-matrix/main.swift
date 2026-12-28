import Foundation
import Metal
setbuf(stdout, nil)

let args = CommandLine.arguments
if args.count < 3 || args.count > 5 {
    print("usage: head_matrix_probe <head_table_dir> <model.safetensors> [recorded_h.bin] [pairs=24]")
    exit(2)
}
let tableDir = args[1], modelPath = args[2]
let recordedPath = args.count > 3 && args[3] != "-" ? args[3] : nil
let pairs = args.count > 4 ? Int(args[4])! : 24
let dev = MTLCreateSystemDefaultDevice()!
let queue = dev.makeCommandQueue()!
let exeURL = URL(fileURLWithPath: CommandLine.arguments[0],
                 relativeTo: URL(fileURLWithPath: FileManager.default.currentDirectoryPath)).standardizedFileURL
let lib = try! dev.makeLibrary(URL: exeURL.deletingLastPathComponent().appendingPathComponent("head_matrix.metallib"))
func pipe(_ name: String) -> MTLComputePipelineState {
    guard let fn = lib.makeFunction(name: name) else { print("missing \(name)"); exit(2) }
    return try! dev.makeComputePipelineState(function: fn)
}
let pHnorm = pipe("head_hnorm"), pMatrix = pipe("head_screen_matrix")
let pGemmStep = pipe("gemm_step"), pGemv = pipe("gemv")
let pArgMaxPart = pipe("argmax_part"), pArgMaxFinal = pipe("argmax_final")
let pReduce = pipe("head_reduce_max"), pCompact = pipe("head_compact")
let pGather = pipe("head_gather"), pFallback = pipe("head_full_fallback"), pPick = pipe("head_pick")
precondition(pMatrix.maxTotalThreadsPerThreadgroup >= 512)

let meta = try! JSONSerialization.jsonObject(with: Data(contentsOf: URL(fileURLWithPath: tableDir + "/meta.json"))) as! [String: Any]
let D = meta["D"] as! Int, rows = meta["rows"] as! Int, nb = meta["nb"] as! Int
precondition(D == 2304 && nb == 72 && rows == 200058)
let VOCAB = rows, CAP = 16384, headParts = (VOCAB + 1023) / 1024
let stride = 400896          // arena.size/4 for the cap-263 check scratch
let TMAX = 8
precondition(D == 2304 && headParts == 196)

func loadBuf(_ path: String, _ bytes: Int) -> MTLBuffer {
    let d = try! Data(contentsOf: URL(fileURLWithPath: path))
    precondition(d.count == bytes, "size \(path): \(d.count) != \(bytes)")
    let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
    d.withUnsafeBytes { memcpy(b.contents(), $0.baseAddress!, bytes) }
    return b
}
let codesb = loadBuf(tableDir + "/codes.bin", rows * nb * 20)
let scalesb = loadBuf(tableDir + "/scales.bin", rows * nb * 2)
let errb = loadBuf(tableDir + "/rowerr.bin", rows * 4)
let rawb: MTLBuffer = {
    let fh = try! FileHandle(forReadingFrom: URL(fileURLWithPath: modelPath))
    let lenData = fh.readData(ofLength: 8)
    let hdrLen = lenData.withUnsafeBytes { $0.load(as: UInt64.self) }
    let hdrData = fh.readData(ofLength: Int(hdrLen))
    let hdr = try! JSONSerialization.jsonObject(with: hdrData) as! [String: Any]
    let key = hdr.keys.first { $0.hasSuffix("unembed.weight") }!
    let item = hdr[key] as! [String: Any]
    let offs = item["data_offsets"] as! [Int]
    let shape = item["shape"] as! [Int]
    precondition(shape[0] >= rows && shape[1] == D)
    fh.seek(toFileOffset: UInt64(8 + Int(hdrLen) + offs[0]))
    let bytes = rows * D * 2
    let b = dev.makeBuffer(length: bytes, options: .storageModeShared)!
    var done = 0
    while done < bytes {
        let n = min(64 << 20, bytes - done)
        let d = fh.readData(ofLength: n); precondition(d.count == n)
        d.withUnsafeBytes { memcpy(b.contents().advanced(by: done), $0.baseAddress!, n) }
        done += n
    }
    try? fh.close()
    return b
}()

func bfRound(_ x: Float) -> Float {
    let u = x.bitPattern
    let r = (u &+ 0x7FFF &+ ((u >> 16) & 1)) & 0xFFFF0000
    return Float(bitPattern: r)
}

// Y layout mirrors Engine scratch: token t begins t*stride floats from the buffer base.
let yb = dev.makeBuffer(length: TMAX * stride * 4, options: .storageModeShared)!
memset(yb.contents(), 0, yb.length)
let yp = yb.contents().bindMemory(to: Float.self, capacity: TMAX * stride)
let rawp = rawb.contents().bindMemory(to: UInt16.self, capacity: rows * D)
var rngState: UInt64 = 0x123456789abcdef
func nextU64() -> UInt64 {
    rngState &+= 0x9E3779B97F4A7C15
    var z = rngState
    z = (z ^ (z >> 30)) &* 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) &* 0x94D049BB133111EB
    return z ^ (z >> 31)
}
func uniform() -> Double { Double(nextU64() >> 11) * (1.0 / 9007199254740992.0) }
func gauss() -> Double {
    let u1 = max(uniform(), 1e-300), u2 = uniform()
    return sqrt(-2.0 * log(u1)) * cos(2.0 * Double.pi * u2)
}
let synthNorms: [Double] = [176.8, 177.4, 176.1, 177.9, 175.5, 178.2, 176.6, 177.0]
let synthAlpha: [Double] = [0.17, 0.19, 0.16, 0.18, 0.17, 0.20, 0.155, 0.175]
var yNorms: [Double] = []
if let recordedPath, let data = try? Data(contentsOf: URL(fileURLWithPath: recordedPath)) {
    precondition(data.count >= TMAX * D * 4, "recorded y needs at least 8*2304 float32 values")
    data.withUnsafeBytes { raw in
        let src = raw.bindMemory(to: Float.self)
        for t in 0..<TMAX {
            var s = 0.0
            for k in 0..<D {
                let v = src[t * D + k]
                yp[t * stride + k] = v
                let dv = Double(v); s += dv * dv
            }
            yNorms.append(s.squareRoot())
        }
    }
    print("Y source=recorded tokens=8 norms=\(yNorms.map { String(format: "%.1f", $0) }.joined(separator: ","))")
} else {
    // Random synthetic y with real activation norm (~177). A random unit direction alone
    // gives a useless screen (most rows survive), so each token mixes a random unembed
    // row direction (strength alpha) with a deterministic Gaussian direction. The result
    // is rounded to BF16, like real engine y values, before norm is measured.
    for t in 0..<TMAX {
        let target = (t * 25037 + 7919) % rows
        var w = [Double](repeating: 0, count: D)
        var wn = 0.0
        for k in 0..<D {
            let f = Float(bitPattern: UInt32(rawp[target * D + k]) << 16)
            w[k] = Double(f); wn += w[k] * w[k]
        }
        wn = wn.squareRoot()
        var noise = [Double](repeating: 0, count: D)
        var nn = 0.0
        for k in 0..<D { noise[k] = gauss(); nn += noise[k] * noise[k] }
        nn = nn.squareRoot()
        let alpha = synthAlpha[t], beta = (1.0 - alpha * alpha).squareRoot()
        var mix = [Double](repeating: 0, count: D)
        var mn = 0.0
        for k in 0..<D {
            mix[k] = alpha * w[k] / wn + beta * noise[k] / nn
            mn += mix[k] * mix[k]
        }
        mn = mn.squareRoot()
        let norm = synthNorms[t]
        var s = 0.0
        for k in 0..<D {
            let v = bfRound(Float(norm * mix[k] / mn))
            yp[t * stride + k] = v
            let dv = Double(v); s += dv * dv
        }
        yNorms.append(s.squareRoot())
    }
    print("Y source=synthetic tokens=8 norms=\(yNorms.map { String(format: "%.1f", $0) }.joined(separator: ","))")
}

// Baseline buffers (full BF16 head with gemm_step + tail gemv + argmax).
let logitsBase = dev.makeBuffer(length: TMAX * stride * 4, options: .storageModeShared)!
let bestBase = dev.makeBuffer(length: TMAX * headParts * 8, options: .storageModeShared)!
let tokensBase = dev.makeBuffer(length: TMAX * 4, options: .storageModeShared)!
let genDummy = dev.makeBuffer(length: TMAX * 4, options: .storageModeShared)!
// Candidate buffers (separate buffers per token for side-by-side 4-stage reduce/compact/gather/pick).
let hnormCand = dev.makeBuffer(length: TMAX * 4, options: .storageModeShared)!
let ctrlCand = dev.makeBuffer(length: TMAX * 20, options: .storageModeShared)!
let fargsCand = dev.makeBuffer(length: TMAX * 12, options: .storageModeShared)!
let lowCand = dev.makeBuffer(length: TMAX * rows * 4, options: .storageModeShared)!
let highCand = dev.makeBuffer(length: TMAX * rows * 4, options: .storageModeShared)!
let partialCand = dev.makeBuffer(length: TMAX * 128 * 4, options: .storageModeShared)!
let idsCand = dev.makeBuffer(length: TMAX * CAP * 4, options: .storageModeShared)!
let candCand = dev.makeBuffer(length: TMAX * CAP * 4, options: .storageModeShared)!
let logitsCand = dev.makeBuffer(length: TMAX * rows * 4, options: .storageModeShared)!
let tokensCand = dev.makeBuffer(length: TMAX * 4, options: .storageModeShared)!
let genCand = dev.makeBuffer(length: TMAX * 4, options: .storageModeShared)!
let ctrlp = ctrlCand.contents().bindMemory(to: UInt32.self, capacity: TMAX * 5)
let fargsp = fargsCand.contents().bindMemory(to: UInt32.self, capacity: TMAX * 3)
for t in 0..<TMAX {
    ctrlp[t * 5 + 1] = 1; ctrlp[t * 5 + 2] = 1
    fargsp[t * 3 + 1] = 1; fargsp[t * 3 + 2] = 1
}

struct GemmArgs { var cols, round, stride, tokens: UInt32 }
struct HeadMatrixArgs { var rows, nb, yStride, tokens: UInt32 }
struct HeadReduceArgs { var rows: UInt32 }
struct HeadCompactArgs { var rows, cap, ng: UInt32 }
struct HeadGatherArgs { var cols: UInt32 }
struct HeadFallbackArgs { var cols, cap: UInt32 }
struct HeadPickArgs { var rows, cap: UInt32 }

func setBytes<A>(_ e: MTLComputeCommandEncoder, _ v: A, _ index: Int) {
    var x = v
    withUnsafeBytes(of: &x) { e.setBytes($0.baseAddress!, length: $0.count, index: index) }
}

let rowsMain = VOCAB / 16 * 16

func encodeBaseline(_ T: Int, _ e: MTLComputeCommandEncoder) {
    // Stage 1: gemm_step unembed (VOCAB/16*16 rows) + the 10-row gemv tail per token.
    e.setComputePipelineState(pGemmStep)
    e.setBuffer(rawb, offset: 0, index: 0)
    e.setBuffer(yb, offset: 0, index: 1)
    e.setBuffer(logitsBase, offset: 0, index: 2)
    setBytes(e, GemmArgs(cols: UInt32(D), round: 0, stride: UInt32(stride), tokens: UInt32(T)), 3)
    e.dispatchThreadgroups(MTLSize(width: rowsMain / 16, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
    for t in 0..<T {
        e.setComputePipelineState(pGemv)
        e.setBuffer(rawb, offset: rowsMain * D * 2, index: 0)
        e.setBuffer(yb, offset: t * stride * 4, index: 1)
        e.setBuffer(logitsBase, offset: (t * stride + rowsMain) * 4, index: 2)
        setBytes(e, SIMD2<UInt32>(UInt32(D), 0), 3)
        e.dispatchThreadgroups(MTLSize(width: (VOCAB - rowsMain) / 2, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 2: argmax_part for all tokens in one stage.
    for t in 0..<T {
        e.setComputePipelineState(pArgMaxPart)
        e.setBuffer(logitsBase, offset: t * stride * 4, index: 0)
        e.setBuffer(bestBase, offset: t * headParts * 8, index: 1)
        setBytes(e, UInt32(VOCAB), 2)
        e.dispatchThreadgroups(MTLSize(width: headParts, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 3..: argmax_final per token, mirroring the engine's per-token barriers.
    for t in 0..<T {
        if t > 0 { e.memoryBarrier(scope: .buffers) }
        e.setComputePipelineState(pArgMaxFinal)
        e.setBuffer(bestBase, offset: t * headParts * 8, index: 0)
        e.setBuffer(tokensBase, offset: t * 4, index: 1)
        e.setBuffer(genDummy, offset: t * 4, index: 2)
        setBytes(e, SIMD2<UInt32>(UInt32(headParts), 0), 3)
        e.dispatchThreads(MTLSize(width: 1, height: 1, depth: 1),
                          threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
    }
}

func encodeCandidate(_ T: Int, _ e: MTLComputeCommandEncoder) {
    // Stage 1: hnorm for all tokens side by side (separate hnorm/ctrl per token).
    for t in 0..<T {
        e.setComputePipelineState(pHnorm)
        e.setBuffer(yb, offset: t * stride * 4, index: 0)
        e.setBuffer(hnormCand, offset: t * 4, index: 1)
        e.setBuffer(ctrlCand, offset: t * 20, index: 2)
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 2: one matrix-form 5-bit screen for all tokens (1563 groups x 512 threads).
    e.setComputePipelineState(pMatrix)
    e.setBuffer(codesb, offset: 0, index: 0)
    e.setBuffer(scalesb, offset: 0, index: 1)
    e.setBuffer(errb, offset: 0, index: 2)
    e.setBuffer(yb, offset: 0, index: 3)
    e.setBuffer(hnormCand, offset: 0, index: 4)
    e.setBuffer(lowCand, offset: 0, index: 5)
    e.setBuffer(highCand, offset: 0, index: 6)
    setBytes(e, HeadMatrixArgs(rows: UInt32(rows), nb: UInt32(nb), yStride: UInt32(stride), tokens: UInt32(T)), 7)
    e.dispatchThreadgroups(MTLSize(width: (rows + 127) / 128, height: 1, depth: 1),
                           threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))
    e.memoryBarrier(scope: .buffers)
    // Stage 3: reduce_max for all tokens side by side.
    for t in 0..<T {
        e.setComputePipelineState(pReduce)
        e.setBuffer(lowCand, offset: t * rows * 4, index: 0)
        e.setBuffer(partialCand, offset: t * 128 * 4, index: 1)
        e.setBuffer(ctrlCand, offset: t * 20, index: 2)
        e.setBuffer(fargsCand, offset: t * 12, index: 3)
        setBytes(e, HeadReduceArgs(rows: UInt32(rows)), 4)
        e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 4: compact for all tokens side by side.
    for t in 0..<T {
        e.setComputePipelineState(pCompact)
        e.setBuffer(highCand, offset: t * rows * 4, index: 0)
        e.setBuffer(partialCand, offset: t * 128 * 4, index: 1)
        e.setBuffer(idsCand, offset: t * CAP * 4, index: 2)
        e.setBuffer(ctrlCand, offset: t * 20, index: 3)
        e.setBuffer(lowCand, offset: t * rows * 4, index: 4)
        e.setBuffer(fargsCand, offset: t * 12, index: 5)
        setBytes(e, HeadCompactArgs(rows: UInt32(rows), cap: UInt32(CAP), ng: 128), 6)
        e.dispatchThreadgroups(MTLSize(width: 128, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 5: gather exact rows + guarded fallback for all tokens side by side.
    for t in 0..<T {
        e.setComputePipelineState(pGather)
        e.setBuffer(rawb, offset: 0, index: 0)
        e.setBuffer(yb, offset: t * stride * 4, index: 1)
        e.setBuffer(idsCand, offset: t * CAP * 4, index: 2)
        e.setBuffer(ctrlCand, offset: t * 20, index: 3)
        e.setBuffer(candCand, offset: t * CAP * 4, index: 4)
        setBytes(e, HeadGatherArgs(cols: UInt32(D)), 5)
        e.dispatchThreadgroups(indirectBuffer: ctrlCand, indirectBufferOffset: t * 20,
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    for t in 0..<T {
        e.setComputePipelineState(pFallback)
        e.setBuffer(rawb, offset: 0, index: 0)
        e.setBuffer(yb, offset: t * stride * 4, index: 1)
        e.setBuffer(logitsCand, offset: t * rows * 4, index: 2)
        e.setBuffer(ctrlCand, offset: t * 20, index: 3)
        setBytes(e, HeadFallbackArgs(cols: UInt32(D), cap: UInt32(CAP)), 4)
        e.dispatchThreadgroups(indirectBuffer: fargsCand, indirectBufferOffset: t * 12,
                               threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
    }
    e.memoryBarrier(scope: .buffers)
    // Stage 6: pick for all tokens side by side (writes separate token/gen per token).
    for t in 0..<T {
        e.setComputePipelineState(pPick)
        e.setBuffer(candCand, offset: t * CAP * 4, index: 0)
        e.setBuffer(idsCand, offset: t * CAP * 4, index: 1)
        e.setBuffer(logitsCand, offset: t * rows * 4, index: 2)
        e.setBuffer(ctrlCand, offset: t * 20, index: 3)
        e.setBuffer(tokensCand, offset: t * 4, index: 4)
        e.setBuffer(genCand, offset: t * 4, index: 5)
        setBytes(e, HeadPickArgs(rows: UInt32(rows), cap: UInt32(CAP)), 6)
        e.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1),
                               threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
    }
}

func runArm(_ T: Int, _ candidate: Bool) -> Double {
    let cb = queue.makeCommandBuffer()!
    let pass = MTLComputePassDescriptor(); pass.dispatchType = .concurrent
    let e = cb.makeComputeCommandEncoder(descriptor: pass)!
    if candidate { encodeCandidate(T, e) } else { encodeBaseline(T, e) }
    e.endEncoding(); cb.commit(); cb.waitUntilCompleted()
    if let err = cb.error { print("GPU error \(err)"); exit(1) }
    return (cb.gpuEndTime - cb.gpuStartTime) * 1e3
}
func med(_ x: [Double]) -> Double {
    let s = x.sorted(); let n = s.count
    return n % 2 == 1 ? s[n / 2] : 0.5 * (s[n / 2 - 1] + s[n / 2])
}
let tBase = tokensBase.contents().bindMemory(to: UInt32.self, capacity: TMAX)
let tCand = tokensCand.contents().bindMemory(to: UInt32.self, capacity: TMAX)

// Warm the GPU clock before any comparisons.
for _ in 0..<20 {
    _ = runArm(8, false)
    _ = runArm(8, true)
}

var allPass = true
for T in [4, 8] {
    let base0 = runArm(T, false)
    let baseTokens = (0..<T).map { tBase[$0] }
    let cand0 = runArm(T, true)
    let candTokens = (0..<T).map { tCand[$0] }
    precondition(baseTokens.count == T && candTokens.count == T)
    guard baseTokens == candTokens else {
        print("TOKEN_MISMATCH width=\(T) baseline=\(baseTokens) candidate=\(candTokens)")
        exit(1)
    }
    var counts: [Int] = [], fallbacks = 0
    for t in 0..<T {
        let n = Int(ctrlp[t * 5 + 0])
        let fb = ctrlp[t * 5 + 3] != 0 || ctrlp[t * 5 + 4] != 0 || n == 0 || n > CAP
        if fb { fallbacks += 1 }
        counts.append(n)
    }
    var ab: [Double] = [], ba: [Double] = [], full: [Double] = [], new: [Double] = []
    for r in 0..<pairs {
        let x: Double, y: Double
        if r % 2 == 0 {
            x = runArm(T, false); y = runArm(T, true)
        } else {
            y = runArm(T, true); x = runArm(T, false)
        }
        full.append(x); new.append(y)
        let d = x - y
        if r % 2 == 0 { ab.append(d) } else { ba.append(d) }
    }
    let faster = zip(full, new).filter { $0 > $1 }.count
    let saved = min(med(ab), med(ba))
    print(String(format: "HEAD width=%d today_ms=%.3f new_ms=%.3f AB_saved=%.3f BA_saved=%.3f faster=%d/%d same_tokens=1 counts=%@ fallback=%d",
                 T, med(full), med(new), med(ab), med(ba), faster, pairs,
                 counts.map(String.init).joined(separator: ","), fallbacks))
    if saved < 0.30 { allPass = false }
    _ = base0; _ = cand0
}
print(allPass ? "VERDICT_PASS_SAVES_AT_LEAST_0_30_BOTH_WIDTHS" : "VERDICT_KILL_SAVES_UNDER_0_30")
