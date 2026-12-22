#!/usr/bin/env python3
"""Store the dense attention weights in 12 bits, without loss, in engine/build/packed (1 GB). Optional: about 6% faster writing.

Usage: python3 engine/build_packed.py MODEL_SAFETENSORS [OUT_DIR]

Every value is decoded again and compared. ready.json ties the files to this model file and this folder:
after moving or copying either, run it again. The engine reads the original weights when they do not match.
"""
import ctypes as c
import json
import pathlib
import subprocess
import sys
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
SHAPES = {"wq_du": (3072, 2304), "wk_dv": (1024, 2304), "wv_dv": (1024, 2304),
          "wr_du": (384, 2304), "gate_attn": (3072, 2304), "wo_ud": (2304, 3072)}


def stamp(path):
    s = path.stat()
    return [s.st_dev, s.st_ino, s.st_size, *divmod(s.st_mtime_ns, 10**9), *divmod(s.st_ctime_ns, 10**9)]


def main(model, out):
    out.mkdir(parents=True, exist_ok=True)
    (out / "ready.json").unlink(missing_ok=True)
    before = stamp(model)
    with tempfile.TemporaryDirectory() as tmp:
        lib = f"{tmp}/pack.dylib"
        subprocess.run(["xcrun", "clang++", "-O3", "-std=c++17", "-fPIC", "-dynamiclib", str(HERE / "pack.cpp"), "-o", lib], check=True)
        pack = c.CDLL(lib).pack_lossless
        pack.argtypes = [c.c_char_p, c.c_uint, c.c_uint, c.c_void_p, c.c_void_p]
        matrices, raw = [], 0
        with model.open("rb") as f, (out / "weights.new").open("wb") as weights, \
                (out / "map.new").open("wb") as order, (out / "layout.new").open("w") as layout:
            n = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(n))
            for layer in range(24):
                for name, (rows, cols) in SHAPES.items():
                    key = f"layers.{layer}.attn.{name}.weight"
                    t = header["model.llm." + key]
                    size = rows * cols * 2
                    if t["shape"] != [rows, cols] or t["dtype"] != "BF16":
                        raise SystemExit(f"{key}: unexpected shape or type")
                    f.seek(8 + n + t["data_offsets"][0])
                    store, rowmap = (c.c_byte * size)(), (c.c_byte * (rows * 8))()
                    data = f.read(size)
                    if len(data) != size:
                        raise SystemExit(f"{key}: the model file is cut short")
                    packed = pack(data, rows, cols, store, rowmap)
                    if packed < 0:
                        raise SystemExit(f"{key}: a packed value differs from its source")
                    matrices.append(dict(name=key, rows=rows, cols=cols, packed=packed, compact=weights.tell(), map=order.tell()))
                    print(key, rows, cols, packed, raw, weights.tell(), order.tell(), file=layout)
                    weights.write(memoryview(store)[: size - packed * cols // 2])
                    order.write(rowmap)
                    raw += size
    if stamp(model) != before:
        raise SystemExit("the model changed while it was read")
    for k in ("layout", "map", "weights"):  # a running engine keeps the old files it has mapped
        (out / f"{k}.new").replace(out / k)
    files = {"model": before, **{k: stamp(out / k) for k in ("layout", "map", "weights")}}
    (out / "ready.json").write_text(json.dumps(dict(version=1, files=files, matrices=matrices)))
    print(f"{len(matrices)} matrices, {raw / 1e9:.2f} GB in {(out / 'weights').stat().st_size / 1e9:.2f} GB, every value checked")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "build/packed")
