"""Fingerprint the live inputs, the scratch executable and the compiler outputs."""

from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read(command):
    return subprocess.check_output(command, text=True).strip()


def main():
    if os.getenv("IX_RUN") != "1" or not os.getenv("IX_SCRATCH"):
        raise RuntimeError("run with ixprobe")
    lab = Path(sys.argv[1])
    data = Path(sys.argv[2])
    folder = lab / "build"
    files = {k: Path(os.environ[k]).resolve() for k in ["WEIGHTS", "IX_RH", "IX_ROUGH"]}
    for d in ("head_table", "packed"):
        for path in sorted((folder / d).iterdir()):
            if path.is_file():
                files[d + "/" + path.name] = path.resolve()
    for d in ("inputs", "gold"):
        for name in ["he0", "he1", "he2", "he3"]:
            files[d + "/" + name + ".ids"] = (data / d / (name + ".ids")).resolve()
    for suffix in ("*.metallib", "*.metal", "*.swift", "narrow"):
        for path in sorted(folder.glob(suffix)):
            files["build/" + path.name] = path.resolve()
    records = {}
    for key, path in files.items():
        before = path.stat()
        checksum = digest(path)
        if path.stat().st_mtime_ns != before.st_mtime_ns:
            raise RuntimeError(f"changed {key}")
        records[key] = dict(
            path=str(path), size=before.st_size, mtime_ns=before.st_mtime_ns, sha256=checksum
        )
    if read(["git", "status", "--porcelain", "--", "engine"]):
        raise RuntimeError("engine modified")
    result = dict(
        engine_tree=read(["git", "rev-parse", "HEAD:engine"]),
        engine_base=read(["git", "rev-parse", "ce6ec7e"]),
        host=read(["sysctl", "-n", "machdep.cpu.brand_string"]),
        macos=read(["sw_vers", "-productVersion"]),
        xcode=read(["xcodebuild", "-version"]),
        precision="stock packed Instruct, NVFP4 and MXFP8, no-fast-math",
        batch=1,
        inputs=records,
    )
    manifest = lab / "pin.json"
    if manifest.exists():
        if result != json.loads(manifest.read_text()):
            raise ValueError("input or build changed")
        print("Verified", len(records), "entries [M]")
    else:
        with manifest.open("x") as out:
            print(json.dumps(result, indent=2), file=out)
        print("Pinned", len(records), "entries [M]")


if __name__ == "__main__":
    main()
