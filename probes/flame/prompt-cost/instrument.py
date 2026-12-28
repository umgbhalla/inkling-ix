"""Separate kernel names in the temporary Engine. Keep a plan for each visit."""
from pathlib import Path
import sys

source, dest = map(Path, sys.argv[1:])
s = source.read_text()


def sub(before, after, count=1):
    global s
    assert s.count(before) == count, before
    s = s.replace(before, after)


sub('func at(_ name: String, _ floats: Int = 0) -> Ref { (scratch, arena.offsets[name]! + floats * 4) }',
    '''func at(_ name: String, _ floats: Int = 0) -> Ref {
        if let p = profile, name == "tiles" || name == "grid" {
            return (p.plans, p.visit * Profile.span + (name == "tiles" ? 256 : 0) + floats * 4)
        }
        return (scratch, arena.offsets[name]! + floats * 4)
    }''')
sub('        let L = "layers.\\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), boundary = l % 6 == 0',
    '        profile?.visit = v\n        let L = "layers.\\(l).", a = L + "attn.", isGlobal = GLOBAL.contains(l), boundary = l % 6 == 0')
sub('        profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))\n', '')
sub('        enc.setComputePipelineState(pipes[kernel]!)\n        profile?.add(kernel)',
    '''        if let p = profile {
            if let previous = p.current, previous != kernel { then() }
            p.add(kernel)
            if kernel.hasPrefix("expert_") || kernel.hasPrefix("rowpair_") {
                enc.setBuffer(fp8Table, offset: 0, index: 8)
            }
        }
        enc.setComputePipelineState(pipes[kernel]!)''', 2)
dest.write_text(s)
