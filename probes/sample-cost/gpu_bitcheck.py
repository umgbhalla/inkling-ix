#!/usr/bin/env python3
"""GPU bitcheck for gumbel.h: shader-to-shader bits equal, GPU hash == CPU hash, GPU vs exact G <2e-5.
CPU bits may differ from GPU (Metal log <=4 ULP); recorded.
usage: gpu_bitcheck.py gen DIR | cmp DIR LIB
"""
import ctypes, random, struct, sys, pathlib
from decimal import Decimal, getcontext
getcontext().prec = 60
mode, d = sys.argv[1], pathlib.Path(sys.argv[2])
d.mkdir(parents=True, exist_ok=True)
if mode == 'gen':
    h1s = [0, 1, 2, 0x00ffffff, 0x01000000, 0x3fffffff, 0x7fffffff, 0x80000000,
           0x80000001, 0xbfffffff, 0xfffffffe, 0xffffffff]
    h0s = [0, 1, 2, 0x00ffffff, 0x01000000, 0x7fffffff, 0xfffffffe, 0xffffffff]
    words = [(a, b) for a in h0s for b in h1s]
    rng = random.Random(20261223)
    words += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(20000)]
    triples = [(0,0,0),(1,0,12345),(200057,17,7),(99999,4096,4294967295),(0xffffffff,0xffffffff,0xffffffff)]
    triples += [(rng.getrandbits(32), rng.getrandbits(32), rng.getrandbits(32)) for _ in range(20000)]
    with open(d/'words.in','wb') as f:
        for h0,h1 in words: f.write(struct.pack('<II', h0, h1))
    with open(d/'triples.in','wb') as f:
        for r,p,s in triples: f.write(struct.pack('<IIII', r, p, s, 0))
    print('gen', len(words), len(triples))
else:
    lib = ctypes.CDLL(sys.argv[3])
    lib.test_from_words.argtypes=[ctypes.c_uint32,ctypes.c_uint32]; lib.test_from_words.restype=ctypes.c_float
    lib.test_noise.argtypes=[ctypes.c_uint32]*3; lib.test_noise.restype=ctypes.c_float
    lib.test_hash.argtypes=[ctypes.c_uint32]*3; lib.test_hash.restype=ctypes.c_uint64
    def bits(x): return struct.unpack('<I', struct.pack('<f', x))[0]
    # 1. GPU hash == CPU hash
    tin = (d/'triples.in').read_bytes(); hout = (d/'hash.out').read_bytes()
    nt = len(hout)//8; hmis = 0
    for i in range(nt):
        r,p,s,_ = struct.unpack_from('<IIII', tin, i*16)
        h0,h1 = struct.unpack_from('<II', hout, i*8)
        z = lib.test_hash(r,p,s)
        if h0 != (z & 0xffffffff) or h1 != (z >> 32): hmis += 1
    print(f'hash GPU vs CPU: n={nt} mismatches={hmis}')
    if hmis: raise SystemExit(1)
    # 2. Shader-to-shader: noise kernel vs words kernel on GPU hash words
    nout = (d/'triples.out').read_bytes(); hwout = (d/'hashwords.out').read_bytes()
    smis = 0
    for i in range(nt):
        if bits(struct.unpack_from('<f', nout, i*4)[0]) != bits(struct.unpack_from('<f', hwout, i*4)[0]): smis += 1
    print(f'shader bits noise vs words(on hash): n={nt} mismatches={smis}')
    if smis: raise SystemExit(1)
    # 3. GPU vs exact G <2e-5 on words and triples; CPU bits recorded separately
    def exact_words(h0,h1):
        B=(h1<<32)|h0
        if (h1>>31)==0:
            w=(Decimal(B)+Decimal('0.5'))/Decimal(1<<64); E=-(Decimal(1)-w).ln()
        else:
            C=(~B)&((1<<64)-1); v=(Decimal(C)+Decimal('0.5'))/Decimal(1<<64); E=-v.ln()
        return -(E.ln())
    maxabs=Decimal(0); cpumis=0; maxcpudiff=0.0; nchecked=0
    win=(d/'words.in').read_bytes(); wout=(d/'words.out').read_bytes(); nw=len(wout)//4
    for i in range(nw):
        h0,h1=struct.unpack_from('<II',win,i*8); gpu=struct.unpack_from('<f',wout,i*4)[0]
        ex=exact_words(h0,h1); ae=abs(Decimal.from_float(gpu)-ex)
        if ae>maxabs: maxabs=ae
        cpu=lib.test_from_words(h0,h1)
        if bits(cpu)!=bits(gpu): cpumis+=1
        maxcpudiff=max(maxcpudiff,abs(cpu-gpu)); nchecked+=1
    for i in range(nt):
        h0,h1=struct.unpack_from('<II',hout,i*8); gpu=struct.unpack_from('<f',nout,i*4)[0]
        ex=exact_words(h0,h1); ae=abs(Decimal.from_float(gpu)-ex)
        if ae>maxabs: maxabs=ae
        r,p,s,_=struct.unpack_from('<IIII',tin,i*16); cpu=lib.test_noise(r,p,s)
        if bits(cpu)!=bits(gpu): cpumis+=1
        maxcpudiff=max(maxcpudiff,abs(cpu-gpu)); nchecked+=1
    print(f'GPU vs exact: n={nchecked} max_abs_G={maxabs:.3e} (pass <2e-5)')
    print(f'CPU vs GPU bits: mismatches={cpumis}/{nchecked} max_abs_diff={maxcpudiff:.3e} (recorded only)')
    if maxabs > Decimal('2e-5'): raise SystemExit(1)
    print('GPU_BITCHECK_PASS')
