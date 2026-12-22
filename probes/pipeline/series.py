"""Finite, counterbalanced runs. Keep every attempt, including dirty runs and failures."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import results
import trial

CONTROLS = ["plain", "dflash2"]
TARGETS = [arm for name in ("coda", "direct", "p1")
           for arm in (f"wavefront-{name}", f"loopspec-{name}", f"copyloop-{name}-2")]
TARGETS += [f"copyloop-{name}-6" for name in ("coda", "direct", "p1")]
ARMS = CONTROLS + TARGETS
PERFECT = ["wavefront-coda", "wavefront-free", "wavefront-direct", "loopspec-coda", "copyloop-coda-2"]


def cases(group):
    if group == "mt":
        return [(f"mt{i}", 128, None) for i in range(121, 131)]
    if group == "long":
        # The coordinator withdrew the longest sessions after thermal holds.
        return [(f"s{i}", 256, 200006) for i in range(12) if i not in (3, 7, 11)]
    if group == "gate":
        return [("eos", 64, 200006), ("wrap", 48, None)]
    if group == "detail":
        return [("he0", 128, None)]
    return [(f"he{i}", 128, None) for i in range(4)]


def plan(group, selected=None):
    if group in ("mt", "long") and not selected:
        raise ValueError("provide only surviving arms with their controls")
    arms = selected or (PERFECT if group == "ideal" else ARMS)
    for i, (prompt, count, stop) in enumerate(cases(group)):
        for arm in (arms if i % 2 == 0 else arms[::-1]):
            yield dict(prompt=prompt, count=count, stop=stop, arm=arm, depth=1,
                       oracle=group == "ideal", detail=group in {"detail", "gate"})


def run_one(lab, group, prefix, item, tries):
    root = lab / "raw"
    stem = f"{prefix}-{item['prompt']}-{item['arm']}"
    reference = lab / "gold" / (item["prompt"] + ".ids")
    for attempt in range(1, tries + 1):
        tag = f"{stem}-a{attempt}"
        path = root / f"ixpp-{tag}.out"
        if any((lab / "rejected").glob(path.stem + ".*")):
            continue
        if not path.exists() or not path.with_suffix(".meta").exists():
            print("begin", tag, flush=True)
            try:
                trial.run(SimpleNamespace(lab=lab, tag=tag, **item))
            except (subprocess.CalledProcessError, RuntimeError) as e:
                output = path.read_text() if path.exists() else ""
                timed_out = isinstance(e, subprocess.CalledProcessError) and e.returncode == 3 and not path.exists()
                if not timed_out and "non-nominal heat" not in str(e) + output:
                    raise
                reason = "lease timeout" if timed_out else "heat guard"
                print(reason, tag, flush=True)
                (lab / "rejected").mkdir(exist_ok=True)
                (lab / "rejected" / path.with_suffix(".reason").name).write_text(reason + "\n")
                for p in root.glob(path.stem + ".*"):
                    p.rename(lab / "rejected" / p.name)
                continue
        record = results.read(path)
        if item["arm"] == "plain" and not reference.exists():
            reference.parent.mkdir(exist_ok=True)
            reference.write_text(" ".join(map(str, record["ids"])) + "\n")
        ok = None if not reference.exists() else not results.compare(record["ids"], results.ids(reference))
        row = dict(tag=tag, group=group, **item, clean=record["clean"], matches=ok,
                   tps=round(1000 * (len(record["ids"])-1) / record["wall"], 3) if record["wall"] else None,
                   checks=record["checks"], ticks=record["ticks"])
        print(json.dumps(row), flush=True)
        if record["clean"]:
            break


def main():
    p = argparse.ArgumentParser()
    p.add_argument("lab", type=lambda x: Path(x).resolve(strict=True))
    p.add_argument("group", choices=["he", "ideal", "detail", "gate", "mt", "long"])
    p.add_argument("prefix")
    p.add_argument("--arms", nargs="+")
    p.add_argument("--prompts", nargs="+")
    p.add_argument("--tries", type=int, default=3)
    p.add_argument("--plan-only", action="store_true")
    args = p.parse_args()
    for item in plan(args.group, args.arms):
        if args.prompts and item["prompt"] not in args.prompts:
            continue
        if args.plan_only:
            print(json.dumps(item))
        else:
            run_one(args.lab, args.group, args.prefix, item, args.tries)


if __name__ == "__main__":
    main()
