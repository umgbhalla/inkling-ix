"""Run one short case. Make clean and contaminated traces equally auditable."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from guard import ready

ROOT = Path(__file__).resolve().parents[2]
HERE = ROOT / "probes/pipeline"
PRIMARY = Path(subprocess.check_output(
    ["git", "-C", ROOT, "worktree", "list", "--porcelain"], text=True
).splitlines()[0][len("worktree "):])
TABLES = PRIMARY / "engine/build-instruct"
MODELS = Path.home() / "models"
MODEL = MODELS / "Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
DRAFT = MODELS / "Inkling-2-Mini-DFlash2/model.safetensors"


def command(a):
    env = {k: v for k, v in os.environ.items() if not k.startswith("IX_")}
    env["IX_CHUNK"] = "256"
    if a.stop is not None:
        env["IX_STOP"] = str(a.stop)
    prompt = a.lab / "inputs" / (a.prompt + ".ids")
    if not prompt.is_file():
        raise FileNotFoundError(prompt)
    if a.arm in ("plain", "dflash2"):
        if a.oracle:
            raise ValueError("oracle applies only to the pipeline")
        native = TABLES / "ix"
        if a.detail:
            native = a.lab / "build/control"
            env["IX_LIBRARY"] = str(TABLES / "ix.metallib")
        env["IX_DRAFT"] = str(int(a.arm == "dflash2"))
        if a.arm == "dflash2":
            env["IX_DRAFTER"] = str(DRAFT)
        cmd = [native, "generate", MODEL, prompt, a.count]
    else:
        method, exit_name, *tail = a.arm.split("-")
        if method not in {"loopspec", "wavefront", "copyloop"} or exit_name not in {"p1", "direct", "coda", "free"}:
            raise ValueError(a.arm)
        if a.oracle:
            env["IX_ORACLE"] = str(a.lab / "gold" / prompt.name)
        if exit_name == "free" and not a.oracle:
            raise ValueError("free readout requires --oracle")
        if exit_name == "p1":
            env["IX_P1"] = str(a.lab / "overlay.safetensors")
        env["IX_DETAIL"] = str(int(a.detail))
        cmd = [a.lab / "build/pipeline", MODEL, TABLES / "ix.metallib", prompt, a.count,
               method, exit_name, int(tail[0]) if tail else 0, a.depth]
    return list(map(str, cmd)), env


def preserve(folder, stem):
    trace = folder / "run-1.trace"
    meta = folder / "run-1.meta"
    if (folder / "run-1.out").exists():
        shutil.copyfile(folder / "run-1.out", stem.with_suffix(".out"))
    if trace.exists():
        # Omit names of unrelated processes from the shared evidence.
        rows = [s.split()[:4] for s in trace.read_text().splitlines()]
        stem.with_suffix(".trace").write_text("".join(" ".join(r) + "\n" for r in rows))
    if meta.exists():
        lines = meta.read_text().splitlines()
        stem.with_suffix(".meta").write_text("".join(s + "\n" for s in lines if s.startswith(
            ("probe=", "wall_s=", "pre_load=", "on_ac=", "leases="))))
        print(lines[0], flush=True)


def wait_quiet():
    # Avoid using a GPU burst if ixprobe would already record a busy CPU.
    # Never change the harness idle or contamination thresholds.
    deadline = time.monotonic() + 300
    while time.monotonic() < deadline:
        load = subprocess.check_output(["ps", "-A", "-o", "%cpu="], text=True)
        if max(map(float, load.split()), default=0) <= 60:
            return
        time.sleep(5)


def run(a):
    cmd, env = command(a)
    name = "ixpp-" + a.tag
    if not re.fullmatch(r"ixpp-[a-z0-9-]+", name):
        raise ValueError(name)
    stem = a.lab / "raw" / name
    stem.parent.mkdir(exist_ok=True)
    folder = ROOT / "probes/results/clean" / name
    if folder.exists() or list(stem.parent.glob(name + ".*")):
        raise FileExistsError(name)
    cooldown = a.lab / "endtime"
    if cooldown.exists():
        time.sleep(max(0, cooldown.stat().st_mtime + float(cooldown.read_text()) - time.time()))
    # budget.sh scans the worktrees with du. Avoid contaminating a running
    # measurement. This wait does not claim anything. Only ixprobe takes locks.
    lease = PRIMARY / "probes/.lease/cpu"
    deadline = time.monotonic() + 1800
    while True:
        ready(wait=True)
        wait_quiet()
        if not lease.exists() or time.monotonic() >= deadline:
            break
        subprocess.run([sys.executable, ROOT / "probes/harness/wait_lease.py", lease, "120"], check=True)
    ready()
    budget = subprocess.check_output(["bash", "scripts/budget.sh"], cwd=ROOT, text=True)
    print(budget.strip(), flush=True)
    if not budget.strip() or not all(s.startswith("ok ") for s in budget.splitlines()):
        raise RuntimeError("budget not clear")
    ready(wait=True)
    probe = ["probes/harness/ixprobe", name, "--lease", "cpu,gpu,mem", "--timeout", "65",
             "--repeat", "1", "--max-wait", "1800", "--", sys.executable, "-B", str(HERE / "guard.py"),
             str(stem.with_suffix(".therm")), *cmd]
    spec = {"args": cmd, "ix": {k: v for k, v in env.items() if k.startswith("IX_")}}
    stem.with_suffix(".json").write_text(json.dumps(spec, indent=2) + "\n")
    try:
        subprocess.run(probe, cwd=ROOT, env=env, check=True)
        ready()
    finally:
        preserve(folder, stem)
        trace = stem.with_suffix(".trace")
        busy = 0.55 * sum(float(x.split()[2]) >= 40 for x in trace.read_text().splitlines()) if trace.exists() else 8
        cooldown.write_text(str(10 if busy < 2 else 15 if busy < 4 else 23 if busy < 8 else 30))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lab", type=lambda x: Path(x).resolve(strict=True))
    p.add_argument("tag")
    p.add_argument("prompt")
    p.add_argument("arm")
    p.add_argument("--count", type=int, default=128)
    p.add_argument("--depth", type=int, choices=[1, 2], default=1)
    p.add_argument("--stop", type=int)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--detail", action="store_true")
    run(p.parse_args())
