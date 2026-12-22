"""Capture one token's selected NVFP4 matrices and actual quantized inputs."""

import argparse
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "ref"))
from ixref import formats, ops  # noqa: E402
from ixref.model import Model  # noqa: E402

VISITS = 8
EXPERTS = 8


def ordered_dot(matrix, x):
    """Pre-rounding GEMV with the same scalar chains as the Metal probe."""
    product = (matrix * x).reshape(len(matrix), -1, 64)
    partial = np.zeros((len(matrix), 64), dtype=np.float32)
    for block in range(product.shape[1]):
        partial += product[:, block]
    result = np.zeros(len(matrix), dtype=np.float32)
    for lane in range(64):
        result += partial[:, lane]
    return result


class CaptureComplete(Exception):
    pass


def prepare(model_dir, output):
    output.mkdir()
    model = Model(model_dir / "model-00001-of-00001.safetensors")
    tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
    token = tokenizer.encode("The", add_special_tokens=False).ids[0]
    original_experts, original_linear = ops.experts, ops.linear
    visits = []

    def save(key, array):
        with (output / key).open("ab") as stream:
            np.asarray(array).tofile(stream)

    def capture(w, layer, x, ids, gamma, stats):
        # The reference iterates sorted unique experts, W13 then W2.
        chosen = np.unique(ids)
        if len(chosen) != EXPERTS or layer in visits:
            raise ValueError("expected distinct experts and layers")
        pending = [(e, name) for e in chosen for name in ("w13", "w2")]

        def record(activation, matrix):
            e, name = pending.pop(0)
            prefix = f"model.llm.layers.{layer}.mlp.experts.{name}_weight"
            codes = w.raw(prefix)[e]
            scales = w.raw(prefix + "_scale")[e]
            outer = np.float32(
                w(prefix + "_amax")[e] / w(prefix + "_outer_scale_denominator")[0]
            )
            if codes.dtype != np.uint8 or activation.shape != (1, 2 * codes.shape[1]):
                raise ValueError("unexpected NVFP4 input")
            # Refmath Q1. Precompute the scale table at its original rounding point.
            save(name + ".codes", codes)
            save(name + ".scales", scales)
            save(name + ".table", formats.E4M3 * outer)
            save(name + ".input", activation)
            save(name + ".expected", ordered_dot(matrix, activation))
            return original_linear(activation, matrix)

        with patch.object(ops, "linear", record):
            result = original_experts(w, layer, x, ids, gamma, stats)
        if pending:
            raise ValueError("incomplete reference capture")
        visits.append(layer)
        print("layer", layer, "experts", chosen.tolist())
        if len(visits) == VISITS:
            raise CaptureComplete
        return result

    save("pairs", formats.NIBBLES)
    with patch.object(ops, "experts", capture):
        try:
            model.hidden(np.array([token]))
        except CaptureComplete:
            return
    raise ValueError("insufficient NVFP4 visits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.model_dir, args.output)
