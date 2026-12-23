#!/usr/bin/env python3
"""CPU numerics test for gumbel.h against 80-digit Decimal, plus one-logit-23 head control.
usage: test_gumbel.py LIB.dylib
"""
import ctypes, math, pathlib, random, struct, sys
from decimal import Decimal, getcontext
getcontext().prec = 80
lib = ctypes.CDLL(sys.argv[1])
lib.test_from_words.argtypes = [ctypes.c_uint32, ctypes.c_uint32]; lib.test_from_words.restype = ctypes.c_float
lib.test_noise.argtypes = [ctypes.c_uint32]*3; lib.test_noise.restype = ctypes.c_float
lib.test_hash.argtypes = [ctypes.c_uint32]*3; lib.test_hash.restype = ctypes.c_uint64
lib.test_old_noise.argtypes = [ctypes.c_uint32]*3; lib.test_old_noise.restype = ctypes.c_float
lib.test_naive_lower.argtypes = [ctypes.c_uint32]*2; lib.test_naive_lower.restype = ctypes.c_float
lib.test_tail_wins.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float]
lib.test_tail_wins.restype = ctypes.c_int

def exact_G_words(h0, h1):
    B = (h1 << 32) | h0
    if (h1 >> 31) == 0:
        w = (Decimal(B) + Decimal('0.5')) / Decimal(1 << 64)
        E = -(Decimal(1) - w).ln()
    else:
        C = (~B) & ((1 << 64) - 1)
        v = (Decimal(C) + Decimal('0.5')) / Decimal(1 << 64)
        E = -v.ln()
    return -(E.ln())

def relerr(got, ex):
    return abs(Decimal.from_float(got) - ex) / max(abs(ex), Decimal('1e-300'))

# 1. All ranges, endpoints, and both sides of the branch.
h1s = [0, 1, 2, 0x00ffffff, 0x01000000, 0x3fffffff, 0x7fffffff, 0x80000000,
       0x80000001, 0xbfffffff, 0xfffffffe, 0xffffffff]
h0s = [0, 1, 2, 0x00ffffff, 0x01000000, 0x7fffffff, 0xfffffffe, 0xffffffff]
words = [(a, b) for a in h0s for b in h1s]
rng = random.Random(12345)
words += [(rng.getrandbits(32), rng.getrandbits(32)) for _ in range(20000)]
max_abs = Decimal(0); max_rel = Decimal(0); worst = None; worst_rel = None
for h0, h1 in words:
    got = lib.test_from_words(h0, h1)
    ex = exact_G_words(h0, h1)
    if not math.isfinite(got):
        raise SystemExit(f'nonfinite G for {h0:#x} {h1:#x}')
    ae = abs(Decimal.from_float(got) - ex)
    re = relerr(got, ex)
    if ae > max_abs: max_abs = ae; worst = (h0, h1, got, float(ex))
    if re > max_rel: max_rel = re; worst_rel = (h0, h1, got, float(ex))
print(f'G error over {len(words)} word pairs: max_abs={max_abs:.3e} worst_abs={worst}')
print(f'  max_rel={max_rel:.3e} worst_rel={worst_rel} (relative error near G=0 is unstable; reported only)')
# endpoints and branch values
for h0, h1 in [(0,0),(0xffffffff,0xffffffff),(0xffffffff,0x7fffffff),(0,0x80000000),
               (0xfffffffe,0x7fffffff),(0xffffffff,0x80000000)]:
    g = lib.test_from_words(h0,h1); ex = exact_G_words(h0,h1)
    print(f'  words {h1:08x}:{h0:08x} G={g:.8f} exact={float(ex):.8f} abs={float(abs(Decimal.from_float(g)-ex)):.3e}')

# 2. Tiny-w compensation vs naive -log(1-w): h0 small, h1=0.
for h0 in [0, 1, 2, 0xffff, 0xffffff]:
    g = lib.test_from_words(h0, 0); ex = exact_G_words(h0, 0)
    naive = lib.test_naive_lower(h0, 0)
    print(f'  tiny w h0={h0:#x}: G={g:.8f} exact={float(ex):.8f} naive={naive}')
    if not math.isfinite(g) or abs(Decimal.from_float(g)-ex) > Decimal('1e-4'):
        raise SystemExit('compensated tiny-w branch failed')
if max_abs > Decimal('2e-5'):
    raise SystemExit(f'G abs error too large: {max_abs}')
# relative error around G=0 is unstable; reported above separately, not a pass/fail threshold.

# 3. Hash -> words consistency and G range.
for row, pos, seed in [(0,0,0),(1,0,12345),(200057,17,7),(99999,4096,4294967295)]:
    z = lib.test_hash(row,pos,seed)
    h0, h1 = z & 0xffffffff, z >> 32
    if lib.test_noise(row,pos,seed) != lib.test_from_words(h0,h1):
        raise SystemExit('hash/from_words mismatch')
print('hash/from_words consistency ok')

# 4. One-logit-23 head: one logit 23, 200,057 zero logits, T=1.
rows = 200058
gap = 30.0 * math.tanh(23.0/30.0)
def f32(x): return struct.unpack('f', struct.pack('f', x))[0]
u_hi = f32(0.9999999); u_lo = f32(1e-7)
old_max = -math.log(-math.log(u_hi))
old_min = -math.log(-math.log(u_lo))
skip_bound = -math.log(2.0**-20)  # h1>=4096 => w>=2^-20 => G <= -log(2^-20)
print(f'one-logit-23 gap={gap:.6f} oldG=[{old_min:.6f},{old_max:.6f}] span={old_max-old_min:.6f} skippedG<={skip_bound:.6f}')
assert old_max < gap + old_min, 'old noise bound should make tail impossible'
assert skip_bound < gap + (-3.80788), 'skipped h1>=4096 rows cannot beat hot row'
print('old noise: tail impossible for every seed (max tail G < gap + min row0 G) -> FAIL as required')
# new noise: N seeds, exact event control over every real tail row with h1<4096.
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
tail = sum(lib.test_tail_wins(rows, 0, seed, gap) for seed in range(N))
exact_p = 1.0 / (1.0 + math.exp(gap) / (rows - 1))
exp = N * exact_p
sd = math.sqrt(N * exact_p * (1 - exact_p))
zscore = (tail - exp) / sd if sd else 0
print(f'new noise N={N} tail={tail} expected={exp:.2f} sd={sd:.2f} z={zscore:+.2f}')
if tail == 0 or abs(zscore) > 4:
    raise SystemExit('new noise one-logit-23 check failed')
print('GUMBEL_CPU_TEST_PASS')
