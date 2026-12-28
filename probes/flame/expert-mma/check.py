"""CPU check of the arithmetic model and output lanes. No Metal execution."""
from math import trunc
from struct import pack, unpack


def half(x):
    return unpack("<e", pack("<e", x))[0]


def single(x):
    return unpack("<f", pack("<f", x))[0]


def e4_grid(b):
    """Engine.fp8Table on the 2^-9 grid, including both reserved codes."""
    exponent, fraction = (b >> 3) & 15, b & 7
    magnitude = fraction if exponent == 0 else (8 + fraction) << (exponent - 1)
    return -magnitude if b & 128 else magnitude


def doubled(b):
    return (-1 if b & 8 else 1) * (0, 1, 2, 3, 4, 6, 8, 12)[b & 7]


def nv():
    for byte in range(256):
        pair = byte | byte << 12
        bits = ((pair & 0x00070007) << 9) | ((pair & 0x00080008) << 12)
        values = unpack("<ee", pack("<I", bits))
        assert [x * 32768 for x in values] == [doubled(byte), doubled(byte >> 4)]
        scale = abs(e4_grid(byte)) / 512
        for code in range(16):
            q = single(doubled(code) * scale / 2)
            stored = half(single(2 * q / scale)) if scale else 0
            assert stored == (doubled(code) if scale else 0)


def limbs(n):
    v = half(n / 512)
    hi = trunc(v)
    lo = half(half(v - hi) * 512)
    assert hi * 512 + lo == n
    return hi, lo


def mx():
    # A repeated pair reaches every single-product extreme. For a mixed
    # block every partial sum is bounded by 32 times the largest product.
    grid = list(map(e4_grid, range(256)))
    for v in grid:
        a, b = limbs(v)
        for u in grid:
            c, d = limbs(u)
            dots = [single(32 * x) for x in (a*c, a*d, b*c, b*d)]
            assert max(map(abs, dots)) < 2**24
            hh, hl, lh, ll = map(int, dots)
            assert ((hh * 512 + hl + lh) * 512 + ll) == 32 * v * u


def lanes():
    coords = [(i % 8 // 2 + i // 16 * 4, i % 2 * 2 + i // 8 % 2 * 4 + j)
              for i in range(32) for j in (0, 1)]
    for users in (1, 2, 3, 4):
        actual = sorted((r, k) for r, k in coords if k < users)
        assert actual == [(r, k) for r in range(8) for k in range(users)]


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run without -O to enable checks")
    nv()
    mx()
    lanes()
    print("[M] CPU model passed 256 packed bytes, 4096 scale/code pairs, "
          "65536 repeated MX blocks and 4 output lane layouts")
