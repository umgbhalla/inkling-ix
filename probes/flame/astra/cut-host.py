import sys
s = open(sys.argv[1]).read()
def sub(a, b, n=1):
    global s
    assert s.count(a) == n, (a, s.count(a))
    s = s.replace(a, b)
sub('private var enc: MTLComputeCommandEncoder!', 'private var enc: Cut!')
sub('enc = cb.makeComputeCommandEncoder(descriptor: pass)!', 'enc = Cut(cb.makeComputeCommandEncoder(descriptor: pass)!)')
sub('enc.setComputePipelineState(pipes[kernel]!)', 'enc.start(kernel); enc.setComputePipelineState(pipes[kernel]!)')
sub('profile?.add(matrix.split(separator: ".").suffix(2).joined(separator: "."))', 'enc.matrix = matrix.split(separator: ".").suffix(2).joined(separator: ".")')
sub('Sampling.bind(sampling, kernel, enc,', 'Sampling.bind(sampling, kernel, enc.real,')
s = s.replace('drafter.keep(enc,', 'drafter.keep(enc.real,').replace('drafter.read(enc,', 'drafter.read(enc.real,')
open(sys.argv[2], 'w').write(s)
