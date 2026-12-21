"""Compare every log probability to the original expression on a small trace."""
import json
import runpy
import struct
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np


def test_scores():
    rng = np.random.default_rng(812)
    head = rng.integers(-12, 13, size=(31, 2304)).astype(np.float32) / 16
    states = rng.standard_normal((2, 4, 2304), dtype=np.float32)

    def expected(y):
        z = 30 * np.tanh(y @ head.T / 30).astype(np.float64)
        top = z.max(-1, keepdims=True)
        return z - top - np.log(np.exp(z - top).sum(-1, keepdims=True))

    with TemporaryDirectory() as temp:
        root = Path(temp)
        words = (head.view(np.uint32) >> 16).astype("<u2")
        info = dict(dtype="BF16", shape=list(words.shape), data_offsets=[0, words.nbytes])
        header = json.dumps({"model.llm.unembed.weight": info}).encode()
        header += b" " * (-len(header) % 8)
        model = root / "model-00001-of-00001.safetensors"
        model.write_bytes(struct.pack("<Q", len(header)) + header + words.tobytes())
        trace = root / "trace.bin"
        ref = root / "reference.npz"
        np.savez(ref, tokens=np.array([1, 3, 7, 2]), y=states[1])

        # The final hidden state and pick end each fixed-size record from main.swift.
        with trace.open("wb") as out:
            for pos, y in enumerate(states[0]):
                out.seek((pos + 1) * 2_715_652 - y.nbytes - 4)
                out.write(y.tobytes())
                out.write(struct.pack("<I", pos))

        script = Path(__file__).resolve().parents[1] / "loss.py"
        with patch.object(sys, "argv", list(map(str, [script, root, trace, ref]))):
            result = runpy.run_path(str(script), run_name="__main__")
        for key, y in zip(("a", "b"), states):
            np.testing.assert_array_equal(result[key].view(np.uint64), expected(y).view(np.uint64))
        a, b = result["a"], result["b"]
        kl = (np.exp(b) * (b - a)).sum(-1).mean()
        assert result["mean_kl"].tobytes() == kl.tobytes()
        np.testing.assert_array_equal(result["t"]["next"], np.arange(len(states[0])))
        print("All engine and reference log probabilities match bit for bit.")


if __name__ == "__main__":
    test_scores()
