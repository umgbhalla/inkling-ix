#!/usr/bin/env python3
"""Fold LoRA adapters into a copy of the model. The engine then runs it like any other model file.

  uv run --with numpy python engine/fold_adapter.py MODEL_DIR OUT_DIR ADAPTER=STRENGTH [ADAPTER=STRENGTH ...]

ADAPTER is an adapter_model.safetensors with vLLM's tensor names, next to its adapter_config.json. It may change only the
attention weights (q, k, v, o), which this model stores as BF16. All changes are added first and rounded once.
Rounding weakens a change this small, so strength 1.25 keeps about what the adapter was trained to do at 1.0.
OUT_DIR shares its unchanged data with MODEL_DIR on APFS. Run build_packed.py on the new file afterwards.
"""
import json
import pathlib
import subprocess
import sys

import numpy as np

FILE = "model-00001-of-00001.safetensors"
NAMES = ("wq_du", "wk_dv", "wv_dv", "wo_ud")


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        return json.loads(f.read(n)), 8 + n


def widen(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def nearest(x):
    """BF16 bits of float32 values, ties to even."""
    u = np.ascontiguousarray(x, np.float32).view(np.uint32)
    return ((u.astype(np.uint64) + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)


class Adapter:
    def __init__(self, path, strength):
        self.path, self.strength = path, strength
        c = json.loads((path.parent / "adapter_config.json").read_text())
        odd = [k for k in ("use_dora", "use_rslora", "rank_pattern", "alpha_pattern", "modules_to_save") if c.get(k)]
        if odd:
            raise SystemExit(f"{path}: not supported: {odd}")
        self.scale = c["lora_alpha"] / c["r"]
        self.tensors, self.start = header(path)
        self.tensors.pop("__metadata__", None)
        want = {self.key(l, n, s) for l in range(24) for n in NAMES for s in "AB"}
        if set(self.tensors) != want:
            raise SystemExit(f"{path}: {len(set(self.tensors) ^ want)} tensors are not the 192 expected attention ones")

    @staticmethod
    def key(layer, name, side):
        return f"base_model.model.model.llm.layers.{layer}.attn.{name}.lora_{side}.weight"

    def read(self, *where):
        t = self.tensors[self.key(*where)]
        if t["dtype"] != "F32":
            raise SystemExit(f"{self.path}: expected F32")
        a, b = t["data_offsets"]
        with self.path.open("rb") as f:
            f.seek(self.start + a)
            return np.frombuffer(f.read(b - a), np.float32).reshape(t["shape"])

    def change(self, layer, name):
        return (self.strength * self.scale) * (self.read(layer, name, "B") @ self.read(layer, name, "A"))


def main(model, out, adapters):
    out.mkdir(parents=True)  # never write into a folder that exists
    for f in model.iterdir():
        if f.is_file():
            subprocess.run(["cp", "-c", str(f), str(out / f.name)], check=True)
    tensors, start = header(out / FILE)
    kept, moved, total = [], 0, 0
    with (out / FILE).open("r+b") as f:
        for layer in range(24):
            for name in NAMES:
                t = tensors[f"model.llm.layers.{layer}.attn.{name}.weight"]
                if t["dtype"] != "BF16":
                    raise SystemExit("the attention weights are not BF16")
                a, b = t["data_offsets"]
                f.seek(start + a)
                old = np.frombuffer(f.read(b - a), np.uint16)
                want = sum(x.change(layer, name) for x in adapters)
                if list(want.shape) != t["shape"]:
                    raise SystemExit(f"layer {layer} {name}: shape {want.shape}, expected {t['shape']}")
                want = want.astype(np.float32).ravel()
                was = widen(old)
                new = nearest(was + want)
                if not np.isfinite(widen(new)).all():
                    raise SystemExit("a value is not finite")
                if want.any():
                    kept.append(float(np.vdot(widen(new) - was, want) / np.vdot(want, want)))
                diff = int((new != old).sum())
                moved, total = moved + diff, total + old.size
                if diff:
                    f.seek(start + a)
                    f.write(new.tobytes())
    note = dict(adapters=[dict(file=x.path.parent.name, strength=x.strength) for x in adapters], values_changed=moved, values=total,
                kept=dict(middle=float(np.median(kept)), lowest=min(kept), highest=max(kept)) if kept else None)
    (out / "adapter.json").write_text(json.dumps(note, indent=1) + "\n")
    print(json.dumps(note))


if __name__ == "__main__":
    if len(sys.argv) < 4 or any("=" not in a for a in sys.argv[3:]):
        raise SystemExit(__doc__)
    pairs = [a.rsplit("=", 1) for a in sys.argv[3:]]
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), [Adapter(pathlib.Path(p), float(s)) for p, s in pairs])
