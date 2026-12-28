"""Instrument the lab copy of Cut. No change to persistent model state."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
s = path.read_text()


def before(anchor, extra):
    global s
    assert s.count(anchor) == 1, anchor
    s = s.replace(anchor, extra + "\n" + anchor)


before("    private var enc: Cut!", '''    // Private observation buffers. No real token, KV, history or route result is overwritten.
    private lazy var earlyIDs = device.makeBuffer(length: 12 * 32, options: .storageModePrivate)!
    private lazy var earlyX = device.makeBuffer(length: H * 4, options: .storageModePrivate)!
    private lazy var earlyScores = device.makeBuffer(length: 128 * 4, options: .storageModePrivate)!
    private lazy var earlyGamma = device.makeBuffer(length: 32, options: .storageModePrivate)!
    private lazy var checksum = device.makeBuffer(length: 4096 * 4, options: .storageModePrivate)!''')

before("        // attention inputs (L1-L5)", '''        let plain = active.count == 1 && owners == nil
        let usePass = plain && (Cut.on("pass256") || Cut.on("pass1024"))
        let useResidual = plain && v > 0 && (Cut.on("res256") || Cut.on("res1024"))
        if useResidual {
            // At a pass restart partial is the prelude, while the preceding visit ended in slot 3 or 6.
            let previous = v == 18 ? 3 : v == 30 ? 6 : partial
            norm(slot(previous), L + "mlp_norm.weight", (earlyX, 0))
        }''')
before('        gemv(a + "wq_du.weight"', '''        if useResidual {
            gemv(L + "mlp.gate.weight", (earlyX, 0), (earlyScores, 0), rows: 128, output: .full)
        }''')
before("        // attention (L7-L19)", '''        if useResidual {
            group("route", [(earlyScores, 0), weight(L + "mlp.gate.bias"), (earlyIDs, 0), (earlyGamma, 0)],
                  none, 1, by: 32, token: 0)
            then()
        }
        if useResidual || (usePass && (18..<42).contains(v)) {
            let lines = (Cut.on("res1024") || Cut.on("pass1024")) ? 16384 : 4096
            let bytes = H * (l < 20 ? H/2 : H)
            let offset = useResidual ? 0 : (l-6) * 32
            let table = weight(L + "mlp.experts.w13_weight")
            group("touch_w13", [table, (earlyIDs, offset), (checksum, 0)], SIMD2(UInt32(bytes), UInt32(lines)),
                  8 * lines / 256, by: 256, token: 0)
        }''')
before('        expert(nv, e + "w13_weight"', '''        if usePass && (6..<30).contains(v) {
            // The existing router barrier is complete. Save beside the first expert projection.
            threads("retain_route", [at("ids"), (earlyIDs, (l-6) * 32)], none, 8, token: 0)
        }''')
path.write_text(s)

