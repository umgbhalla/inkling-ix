"""Coordinator entry point. Every GPU process is a separate, rested ixprobe run."""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
from report import combine, rows

build = Path("probes/flame/gaps/build")
stock = Path("engine/build-instruct")
receipts = Path("probes/results/clean")


def run(name, cmd, env):
    folder = receipts / name
    if not folder.exists():
        if subprocess.call(["bash", "scripts/budget.sh"]):
            raise SystemExit("Budget gate paused the run. Resume with the same command once nominal.")
        subprocess.run(["probes/harness/ixprobe", name, "--repeat", "1", "--timeout", "45",
                        "--lease", "gpu,mem", "--", *cmd], env=env, check=True)
    elif not (folder / "run-1.meta").is_file():
        raise SystemExit(f"incomplete receipt: {name}")
    clean = " clean=1 " in (folder / "run-1.meta").read_text().splitlines()[0]
    return folder / "run-1.out", clean


def reference(label, model, prompt, env):
    # Two fresh, short stock generations. The second prompt includes every token from the first.
    prefix = prompt.read_text().split()
    gold = []
    for i, n in enumerate((65, 64)):
        source = prompt
        if i:
            source = build / f"{label}-continued.ids"
            source.write_text(" ".join(prefix + gold) + "\n")
        path, _ = run(f"{label}-stock-{i}", [stock / "ix", "generate", model, source, str(n)], env)
        ids, = [line.split() for line in path.read_text().splitlines() if re.fullmatch(r"\d+( \d+)+", line)]
        assert len(ids) == n, path
        gold.extend(ids)
    dest = build / f"{label}-gold.ids"
    dest.write_text(" ".join(gold) + "\n")
    return dest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("label")
    parser.add_argument("model", type=Path)
    parser.add_argument("drafter", type=Path)
    a = parser.parse_args()
    assert re.fullmatch(r"[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)*", a.label) and "-stock-" not in a.label
    for path in (a.model, a.drafter, build/"gap", stock/"ix", stock/"ix.metallib", stock/"draft_head.bin"):
        assert path.is_file(), path
    signature = hashlib.sha256()
    for path in (a.model, a.drafter, build/"gap", stock/"ix", stock/"ix.metallib", stock/"draft_head.bin"):
        st = path.stat()
        signature.update(str((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)).encode())
    marker = build / (a.label + ".signature")
    if any(receipts.glob(a.label + "-*")):
        if not marker.exists() or marker.read_text() != signature.hexdigest():
            raise SystemExit("use an unused run label for changed inputs")
    else:
        marker.write_text(signature.hexdigest())
    env = dict(os.environ, IX_DRAFT="0")
    for key in ("IX_STOP", "IX_DRAFTER", "IX_CHUNK"):
        env.pop(key, None)
    print("[S] source revision", (build / "revision").read_text().strip(), flush=True)
    fixtures = [Path("engine/tests/data/chat.ids"), Path("probes/instruct/inputs/he2.ids"),
                Path("probes/instruct/inputs/mt121.ids")]
    gold = [reference(f"{a.label}-{p.stem}", a.model, p, env) for p in fixtures]
    def gap(kind, i, j):
        cmd = [build/"gap", kind, a.model, stock/"ix.metallib", fixtures[j], gold[j]]
        settings = dict(env, IX_DRAFT="1", IX_DRAFTER=str(a.drafter)) if kind == "neural" else env
        path, clean = run(f"{a.label}-{kind}-{i:02d}-{fixtures[j].stem}", cmd, settings)
        print(path.read_text().splitlines()[0], flush=True)
        return rows(path) if clean else []

    for i in range(3):
        if gap("plain", i, 0):
            break
    else:
        raise SystemExit("plain bursts contaminated")
    adjacent = 0
    for i in range(24):
        data = gap("neural", i, i % len(fixtures))
        adjacent += sum(bool(r["next_draft_start_s"]) for r in data)
        print(f"[M] clean adjacent={adjacent}", flush=True)
        if adjacent >= 200:
            break
    combine(a.label)


if __name__ == "__main__":
    main()
