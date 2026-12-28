"""CPU check of the BF16 fragments consumed by kernels/lanes.metal."""

import ctypes as c
from pathlib import Path
import subprocess
import tempfile
import unittest


class LanePacking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        lib = Path(tmp.name) / "pack.dylib"
        source = Path(__file__).resolve().parents[1] / "pack.cpp"
        subprocess.run(["xcrun", "clang++", "-std=c++17", "-O2", "-dynamiclib",
                        str(source), "-o", str(lib)], check=True)
        cls.pack = staticmethod(c.CDLL(str(lib)).pack_lanes)
        cls.pack.argtypes = [c.c_void_p, c.c_uint, c.c_uint, c.c_void_p, c.c_void_p]
        cls.pack.restype = c.c_int

    def test_tile_boundary_and_fragment_order(self):
        for eligible in (0, 15, 16, 19, 32):
            with self.subTest(eligible=eligible):
                rows, cols = 32, 48
                source = (c.c_uint16 * (rows * cols))()
                storage = (c.c_uint16 * (rows * cols + 1))()
                order = (c.c_uint32 * (2 * rows))()
                for r in range(rows):
                    for k in range(cols):
                        # Distinct row bases, signs and high nibbles within each lane record.
                        magnitude = (r * 4 << 7) + ((k * 131 + r * 37) % 2048)
                        source[r * cols + k] = magnitude | (((k + r) % 2) << 15)
                    if (r * 13) % rows >= eligible:
                        source[r * cols], source[r * cols + 1] = 0x8000, 0x7f7f
                packed = eligible // 16 * 16
                words = rows * cols - packed * cols // 4
                storage[words] = 0xface
                self.assertEqual(self.pack(source, rows, cols, storage, order), packed)
                self.assertEqual(storage[words], 0xface)
                self.assertEqual(sorted(order[::2]), list(range(rows)))

                # Walk exactly the records read by each SIMD lane. Restore both
                # transposed fragments and scatter them back to original rows.
                restored = [None] * len(source)
                cursor = 0
                for tile in range(0, rows, 16):
                    for block in range(0, cols, 16):
                        for lane in range(32):
                            width = 6 if tile < packed else 8
                            values = storage[cursor:cursor + width]
                            cursor += width
                            if tile < packed:
                                for j in (0, 1):
                                    values.append(sum((values[j + i * 2] >> 12) << (i * 4)
                                                      for i in range(3)))
                            for slot, value in enumerate(values):
                                r = tile + lane % 2 * 2 + lane // 8 % 2 * 4 + slot // 2 % 2 * 8 + slot % 2
                                k = block + lane % 8 // 2 + lane // 16 * 4 + slot // 4 * 8
                                target, base = order[2 * r:2 * r + 2]
                                if tile < packed:
                                    value = base + ((value & 4095) >> 1) + ((value & 1) << 15)
                                restored[target * cols + k] = value
                self.assertEqual(cursor, words)
                self.assertEqual(restored, list(source))

    def test_partial_tile_rejected(self):
        for rows, cols in [(0, 16), (16, 0), (18, 16), (16, 24)]:
            self.assertEqual(self.pack(None, rows, cols, None, None), -1)


if __name__ == "__main__":
    unittest.main()
