"""Text in, text out: tokenises, calls build/ix, prints the continuation.

usage: ix.py MODEL_DIR "prompt" [COUNT]
"""
import pathlib
import subprocess
import sys
import tempfile

from tokenizers import Tokenizer

model = pathlib.Path(sys.argv[1])
tok = Tokenizer.from_file(str(model / "tokenizer.json"))
ids = tok.encode(sys.argv[2], add_special_tokens=False).ids
with tempfile.NamedTemporaryFile("w", suffix=".ids") as f:
    f.write(" ".join(map(str, ids)))
    f.flush()
    ix = pathlib.Path(__file__).parent / "build/ix"
    out = subprocess.run([ix, "generate", model / "model-00001-of-00001.safetensors", f.name, sys.argv[3] if len(sys.argv) > 3 else "32"],
                         stdout=subprocess.PIPE, text=True, check=True).stdout
print(sys.argv[2] + tok.decode([int(i) for i in out.split()]))
