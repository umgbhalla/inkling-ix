from io import BytesIO
import struct
import unittest

from codec import GROUP_BLOCKS, pack, unpack
from verify import verify_tensor


def encode(data):
    blob = BytesIO()
    size = pack(BytesIO(data), len(data), blob)
    assert size == len(blob.getvalue())
    return blob.getvalue()


class BlockCodeTest(unittest.TestCase):
    def test_all_words(self):
        data = struct.pack("<65536H", *range(65536))
        self.assertEqual(b"".join(unpack(BytesIO(encode(data)))), data)

    def test_independent_layout_all_widths(self):
        payload = bytearray()
        descriptors = bytearray()
        data = bytearray()
        for w in range(9):
            top = 255
            delta = [(i * 37) % (1 << w) for i in range(64)]
            delta[-1] = (1 << w) - 1
            low = [(i * 19) % 256 for i in range(64)]
            for d, byte in zip(delta, low):
                word = (byte // 128) * 32768 + (top - d) * 128 + byte % 128
                data.extend(struct.pack("<H", word))
            desc = top + w * 256 + (len(payload) // 8) * 4096
            descriptors.extend(struct.pack("<I", desc))
            payload.extend(low)
            stream = sum(d << (w * i) for i, d in enumerate(delta))
            payload.extend(stream.to_bytes(8 * w, "little"))
        expected = struct.pack("<QQ", len(data), 16) + descriptors + payload
        self.assertEqual(encode(data), expected)
        self.assertEqual(b"".join(unpack(BytesIO(expected))), data)

    def test_max_offset_and_group_reset(self):
        block = b"\x00\x00\xff\xff" * 32
        data = block * (GROUP_BLOCKS + 1)
        blob = encode(data)
        self.assertEqual(
            struct.unpack_from("<QQQ", blob), (len(data), 24, 24 + GROUP_BLOCKS * 132)
        )
        (last,) = struct.unpack_from("<I", blob, 24 + 4 * (GROUP_BLOCKS - 1))
        self.assertEqual(last >> 12, (GROUP_BLOCKS - 1) * 16)
        self.assertEqual(b"".join(unpack(BytesIO(blob))), data)

    def test_bad_inputs(self):
        for data in [b"", bytes(127), bytes(129)]:
            with self.assertRaises(ValueError):
                encode(data)
        with self.assertRaises(ValueError):
            pack(BytesIO(bytes(127)), 128, BytesIO())
        blob = encode(b"\x00\x00\x80\x00" * 32)
        for damaged in [b"", blob[:9], blob[:-1], blob + b"x"]:
            with self.assertRaises(ValueError):
                list(unpack(BytesIO(damaged)))
        for index, value in [(8, 0), (17, 9), (17, 17), (16, 0)]:
            damaged = bytearray(blob)
            damaged[index] = value
            with self.assertRaises(ValueError):
                list(unpack(BytesIO(damaged)))

    def test_source_position_and_accounting(self):
        raw = b"\x00\x80" * 64
        result = verify_tensor(BytesIO(b"skip" + raw), 4, len(raw), BytesIO())
        self.assertEqual(
            result,
            dict(tensors=1, raw=128, header=16, descriptors=4, payload=64, packed=84),
        )

    def test_scopes(self):
        from verify import scopes

        self.assertEqual(dict(scopes("model.visual.backbone", 128)), {"all": 1})
        self.assertEqual(
            dict(scopes("model.llm.embed.weight", 1_000_000)), {"all": 1, "text": 1}
        )
        for layer, count in [(5, 1), (6, 3), (17, 3), (18, 1)]:
            name = f"model.llm.layers.{layer}.attn"
            self.assertEqual(
                dict(scopes(name, 1_000_000))["entropy_probe_scope"], count
            )
            self.assertNotIn("entropy_probe_scope", dict(scopes(name, 999_999)))
        self.assertEqual(
            dict(scopes("model.llm.unembed.weight", 1_000_000))["entropy_probe_scope"],
            1,
        )
