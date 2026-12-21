#!/usr/bin/env python3
"""Build the certified 5-bit head table into engine/build/head_table.

Usage: python3.12 engine/build_head.py MODEL_SAFETENSORS [OUT_DIR]
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ref"))
from ixref.head_screen import build_table, VOCAB  # noqa: E402

if len(sys.argv) < 2:
    print(__doc__)
    raise SystemExit(2)
model = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "engine/build/head_table"
print(build_table(model, out, rows=VOCAB, bits=5))
