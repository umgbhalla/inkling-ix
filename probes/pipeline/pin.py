"""Record all immutable model, executable, table and input fingerprints before timings."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from trial import MODEL, DRAFT, ROOT, TABLES
from overlay import ADAPTER, BASE, EXPECTED


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def cmd(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def pin(lab):
    assert os.getenv("IX_RUN") == "1"
    tables = [TABLES / key for key in ("ix", "ix.metallib", "draft_head.bin")]
    for subdir in ("packed", "head_table"):
        tables.extend(sorted(p for p in (TABLES / subdir).iterdir() if p.is_file()))
    paths = [MODEL, DRAFT, *tables]
    hashes = {str(path): digest(path) for path in paths}
    assert hashes[str(MODEL)] == BASE
    for path in [lab / "adapter/adapter_model.safetensors", lab / "adapter/adapter_config.json",
                 lab / "overlay.safetensors", lab / "build/pipeline", lab / "build/control",
                 *sorted((lab / "inputs").glob("*.ids"))]:
        hashes[str(path.relative_to(lab))] = digest(path)
    assert hashes["adapter/adapter_model.safetensors"] == ADAPTER
    assert hashes["overlay.safetensors"] == EXPECTED
    pin = dict(
        revision=cmd("git", "rev-parse", "HEAD"), engine_tree=cmd("git", "rev-parse", "HEAD:engine"),
        chip=cmd("sysctl", "-n", "machdep.cpu.brand_string"), os=cmd("sw_vers", "-buildVersion"),
        swift=cmd("swiftc", "--version"), hashes=hashes, batch=1, greedy=True, chunk_limit=256,
        precision="Unchanged BF16 and NVFP4/MXFP8 experts with FP32 accumulation",
        target_revision="fcd43a4241eb71e9f56f5f4d4bb125438cc613d9",
        adapter="tarat122/inkling-selfspec-p1-draft", adapter_revision="de258f0f3a5d298dfc1ea2e5fd876ac00308f71e",
    )
    with (lab / "pin.json").open("x") as out:
        json.dump(pin, out, indent=2, sort_keys=True)
        out.write("\n")
    print("verified", len(hashes), "SHA256 hashes [M]", pin["chip"], pin["os"])


if __name__ == "__main__":
    pin(Path(sys.argv[1]).resolve())
