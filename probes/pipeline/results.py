"""Read native and pipeline outputs. Compare IDs only after the timed process exits."""
from __future__ import annotations

import json
from pathlib import Path
import re
from itertools import zip_longest


def ids(path):
    return [int(x) for x in path.read_text().split()]


def compare(actual, expected):
    return [(i, ref, got) for i, (ref, got) in enumerate(zip_longest(expected, actual)) if ref != got]


def read(path: Path):
    lines = path.read_text().splitlines()
    details = [json.loads(line) for line in lines if line.startswith("{")]
    d = details[0] if details else {}
    clean = path.with_suffix(".meta").read_text().splitlines()[0].split()[2] == "clean=1"
    if "ids" in d:
        c, t = d["counts"], d["times"]
        if d["depth"] == 1 and c["checkCalls"]:
            # Two warmup sweeps, then two after each reset or one after a
            # successful fallback. A retained copy adds an output, not a check.
            expected = c["checkCalls"] + 2 * (1 + c["restart"]) + c["fallback"]
            if expected != c["ticks"]:
                raise ValueError(f"unaccounted sweeps in {path}")
            if "stop" not in d and c["checkCalls"] + c["keptCopies"] != len(d["ids"]) - 1:
                raise ValueError(f"unaccounted outputs in {path}")
        # There is a second prelude for the adapter, but the recorded core count
        # already includes that stream. Only the adapted shallow coda runs.
        prelude = c["entered"] * (2 if d["exit"] == "p1" else 1)
        visits = 6 * prelude + 12 * c["coreRows"] + 6 * c["codaRows"]
        return dict(
            body_visits=visits,
            clean=clean, ids=d["ids"], prompt=d["prompt"], prefill=d["promptMS"], wall=d["decodeMS"],
            gpu=t["gpuMS"], ticks=c["ticks"], checks=c["checkCalls"], guesses=t.get("guessTicks"),
            cases=c["draftCalls"], fallback_calls=c["fallbackCalls"], accepted=c["accepted"],
            primary=c["primary"], fallback=c["fallback"], forks=c["forks"], restarts=c["restart"],
            entered=c["entered"], core_rows=c["coreRows"], coda_rows=c["codaRows"], peak=c["largest"],
            copied=c["copied"], survived=c["survived"], checked_copies=c["checkedCopies"],
            kept_copies=c["keptCopies"], discarded=c["truncated"], guess_ms=t.get("guessMS"),
            guess_gpu=t.get("guessGPU"), check_ms=t["verifyMS"], check_gpu=t["verifyGPU"],
            joint=t.get("jointTicks"), encode=t["encodeMS"], wait=t["waitMS"], fill=t["fillMS"],
            stages=t["byStage"], state=d.get("state"))
    row = next(x for x in lines if x.startswith("prompt "))
    native = re.fullmatch(r"prompt (\d+) tokens in ([\d.]+) s \| decode (\d+) tokens"
                          r"(?:: ([\d.]+) tok/s, ([\d.]+) ms wall, ([\d.]+) ms GPU per token)?"
                          r"(?: \|.*)?", row)
    if native is None:
        raise ValueError(row)
    n = int(native[3])
    actual = next([int(t) for t in s.split()] for s in lines if re.fullmatch(r"\d+(?: \d+)*", s))
    if n + 1 != len(actual):
        raise ValueError("native token count differs")
    # The stock binary prints the rate to one decimal place. Keep that precision.
    wall = d.get("decodeMS", n * 1000 / float(native[4]) if n else 0)
    gpu = d.get("gpuMS", n * float(native[6]) if n else 0)
    copy = re.search(r"(\d+) copy steps kept (\d+) of (\d+) guesses", row)
    neural = re.search(r"(\d+) neural steps kept (\d+) of (\d+) guesses", row)
    copies, copy_kept, copy_guessed = map(int, copy.groups() if copy else (0, 0, 0))
    calls, kept, guessed = map(int, neural.groups() if neural else (0, 0, 0))
    # Each accepted guess saves one extra target call. Includes scalar steps
    # at the end. Early stop can cut a step short, use diagnostic counts then.
    checks = int(d["checkCalls"] + d["plain"]) if d else n - kept - copy_kept
    # A target step always processes its anchor as well as each proposed ID.
    target_rows = checks + guessed + copy_guessed
    state = next((x.split()[1] for x in lines if x.startswith("state ")), None)
    return dict(clean=clean, ids=actual, prompt=int(native[1]), prefill=float(native[2])*1000, wall=wall,
                body_visits=48*target_rows, target_rows=target_rows,
                gpu=gpu, ticks=None, checks=checks, accepted=kept+copy_kept, guesses=calls, cases=guessed,
                primary=kept, copy_calls=copies, copied=copy_guessed, kept_copies=copy_kept, state=state,
                guess_ms=d.get("draftWall"), guess_gpu=d.get("draftGPU"), check_ms=d.get("checkWall"),
                check_gpu=d.get("checkGPU"), lookup_ms=d.get("lookupMS"), lookup_calls=d.get("lookupCalls"),
                spec_checks=d.get("checkCalls"), stages={})
