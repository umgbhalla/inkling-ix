"""Compute diagnostics offline. Keep all attempts, use the first clean attempt per cell."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
from collections import defaultdict

from results import read, ids, compare


def dump(path, rows):
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w") as out:
        w = csv.DictWriter(out, fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def ratio(n, d):
    return n / d if d else None


def middle_dip(trace):
    """Flag sampled interruptions for a separate repeat. Never discard based on speed."""
    if not trace.is_file():
        return None
    activity = [float(s.split()[2]) for s in trace.read_text().splitlines()]
    busy = [i for i, x in enumerate(activity) if x >= 80]
    return len(busy) > 1 and any(x <= 10 for x in activity[busy[0]+1:busy[-1]])


def summarize(rows):
    def total(key):
        return sum(r.get(key) or 0 for r in rows)

    n, wall, gpu = total("decoded"), total("wall"), total("gpu")
    checks, guesses, ticks = total("checks"), total("guesses"), total("ticks")
    if rows[0]["ticks"] is None:
        ticks = None  # Native target calls cover every pass. They are not pipeline sweeps.
    # Native diagnostic times cover speculative calls only. Native throughput
    # includes all scalar calls too. Pipeline calls may guess and verify together.
    checks_timed = total("spec_checks") if rows[0].get("spec_checks") is not None else checks
    out = dict(prompts=len(rows), output=total("output"), decoded=n, wall_ms=wall, gpu_ms=gpu,
               tok_s=ratio(1000*n, wall), wall_ms_tok=ratio(wall, n), gpu_ms_tok=ratio(gpu, n),
               checks=checks, guesses=guesses, ticks=ticks, joint=total("joint"),
               tok_check=ratio(n, checks), tok_tick=ratio(n, ticks), wall_ms_tick=ratio(wall, ticks),
               wall_ms_per_commit_round=ratio(wall, checks), checked_calls_timed=checks_timed,
               ms_guess=ratio(total("guess_ms"), guesses) if total("guess_ms") else None,
               gpu_guess=ratio(total("guess_gpu"), guesses) if total("guess_gpu") else None,
               ms_check=ratio(total("check_ms"), checks_timed) if total("check_ms") else None,
               gpu_check=ratio(total("check_gpu"), checks_timed) if total("check_gpu") else None,
               refill_ms_tok=ratio(total("fill"), n), residual_ms_tok=ratio(wall-gpu, n),
               prompt_ms=total("prefill"), all_tokens_equal=all(r["exact"] for r in rows))
    if "body_visits" in rows[0]:
        out["body_visits"] = total("body_visits")
        out["visits_per_output"] = ratio(total("body_visits"), n)
        out["target_rows"] = total("target_rows") if "target_rows" in rows[0] else None
    for key in ("accepted", "primary", "forks", "fallback", "restarts", "copied",
                "survived", "checked_copies", "kept_copies", "discarded", "entered", "core_rows", "coda_rows"):
        if any(key in r for r in rows):
            out[key] = total(key)
    for key in ("prelude+fork+load", "core+save", "coda", "head"):
        if key in rows[0]:
            out[key + "_gpu_ms_tok"] = ratio(total(key), n)
    return out


def audit(lab: Path, out: Path):
    attempts, mismatches, missing, blocked = [], [], [], []
    pattern = re.compile(r"ixpp-([a-z0-9]+)-([a-z0-9]+)-([a-z0-9-]+)-a(\d+)")
    files = [p for folder in ("raw", "rejected") for p in (lab / folder).glob("*.out")]
    for path in sorted(files):
        m = pattern.fullmatch(path.stem)
        if not m or not path.with_suffix(".meta").is_file():
            continue
        group, prompt, arm, attempt = m.groups()
        guard = path.parent.name == "raw"
        if not guard and not any(s.startswith(("prompt ", "{")) for s in path.read_text().splitlines()):
            blocked.append(dict(run=path.stem, reason="guard", output="none"))
            continue
        d = read(path)
        expected = lab / "gold" / (prompt + ".ids")
        if not expected.exists():
            missing.append(str(path))
            continue
        ref, actual = ids(expected), d.pop("ids")
        delta = compare(actual, ref)
        for i, x, y in delta:
            mismatches.append(dict(run=path.stem, position=i, expected=x, received=y))
        stages = d.pop("stages")
        if "joint" in stages:
            stages["joint_gpu_ms"] = stages.pop("joint")
        record = dict(run=path.stem, group=group, input=prompt, arm=arm, attempt=int(attempt), guard=guard,
                      exact=not delta, mismatches=len(delta), output=len(actual), decoded=len(actual)-1,
                      tok_s=ratio(1000*(len(actual)-1), d["wall"]),
                      gpu_dip=middle_dip(path.with_suffix(".trace")), **stages, **d)
        attempts.append(record)
    for failed in sorted((lab / "rejected").glob("*.reason")):
        if not failed.with_suffix(".out").exists():
            blocked.append(dict(run=failed.stem, reason=failed.read_text().strip(), output="none"))
    attempts.sort(key=lambda r: (r["group"], r["input"], r["arm"], r["attempt"]))
    chosen = {}
    states = {}
    for r in attempts:
        if r["arm"] == "plain" and r["state"] and r["guard"] and r["clean"]:
            states.setdefault((r["group"], r["input"]), r["state"])
    for row in attempts:
        key = row["group"], row["input"], row["arm"]
        ref = states.get(key[:2])
        row["state_equal"] = row["state"] == ref if ref and row["state"] else None
        if row["clean"] and row["guard"] and key not in chosen:
            chosen[key] = row
            row["use"] = True
        else:
            row["use"] = False
    grouped = defaultdict(list)
    for r in chosen.values():
        grouped[r["group"], r["arm"]].append(r)
    summary = [dict(group=g, arm=arm, **summarize(rows)) for (g, arm), rows in sorted(grouped.items())]
    out.mkdir(exist_ok=True, parents=True)
    dump(out / "attempts.csv", attempts)
    dump(out / "aggregate.csv", summary)
    dump(out / "mismatches.csv", mismatches)
    dump(out / "blocked.csv", blocked)
    (out / "missing.json").write_text(json.dumps(missing, indent=2) + "\n")
    return attempts, summary, mismatches, missing


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("lab", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    attempts, summary, mismatches, missing = audit(args.lab, args.out)
    print("attempts", len(attempts), "selected", sum(x["use"] for x in attempts),
          "ID mismatches", len(mismatches), "state mismatches", sum(x["state_equal"] is False for x in attempts),
          "missing references", len(missing), "[M]")
    for r in summary:
        print(r["group"], r["arm"], r["prompts"], round(r["tok_s"] or 0, 2), "[M]")
