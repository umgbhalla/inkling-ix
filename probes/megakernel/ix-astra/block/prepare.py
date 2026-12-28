"""Reuse the exact recorded routes, tile plan, engine bindings and arena of the read control."""
from pathlib import Path
import sys

src = Path('../../ix-metal/expert_read_probe.swift').read_text()


def section(start, end):
    a = src.index(start)
    return src[a:src.index(end, a)]


text = section('import Foundation', 'let args =') + '''
let folder = URL(fileURLWithPath:CommandLine.arguments[0]).deletingLastPathComponent()
let modelPath = NSHomeDirectory()+"/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
let engineLibPath = "engine/build-instruct/ix.metallib", probeLibPath = folder.appendingPathComponent("block.metallib").path
let routeFolder = "probes/megakernel/ix-metal/"
let width = Int(CommandLine.arguments[1])!
precondition([1,4,8].contains(width))
'''
text += section('let dev =', 'let pRead13 =')
text += section('let pWarm =', 'do {\n    let base = scratch')
text += section('let distinctBuf =', '// Warm load first').replace('pass.dispatchType = .concurrent', 'pass.dispatchType = .serial')
text += section('let layers44:', 'func encodeRead(')
text += section('func encodeReal(', 'func runCheck(')
Path(sys.argv[1]).write_text(text + Path('body.swift').read_text())
