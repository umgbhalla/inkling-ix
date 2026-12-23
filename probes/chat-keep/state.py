"""Check the observer against an independent plain token transcript and a fresh process."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

from cases import COUNT, cases
from check import VOCAB, fingerprint, parse_ids, require, settings, validate_answer


def target_bytes(end):
    """Live global/local key and value rows, then the convolution inputs the next step reads."""
    return (8 * 2 * end * 2048, 40 * 2 * min(end, 1023) * 2048,
            48 * min(end, 3) * (2 * 1024 + 2 * 2304) * 4)


def check_hashes(actual, sizes, label):
    require(len(actual) == len(sizes), f"{label} missing component")
    for item, n in zip(actual, sizes):
        require(re.fullmatch(f"{n}:[0-9a-f]{{64}}", item), f"{label} expected {n} bytes [S]")


def validate(case, gold, result):
    mode = result["mode"]
    end = len(case.reread)
    cursor = end + len(gold) - 1
    require(result["case"] == case.name and result["prompt_hash"] == fingerprint(case), "wrong state fixture")
    require(result["capacity"] in (end + COUNT, 16384), "wrong capacity")
    require(result["chunk"] == 256, "unexpected prompt chunk size")
    require(result["cursor"] == cursor, "wrong final cursor")
    require(result["first"] == gold[0] and tuple(result["ids"]) == tuple(gold), "wrong answer")
    if mode != "fresh":
        check_hashes(result["before"], target_bytes(case.cursor), "first answer")
        cuts = [sum(case.cuts[:i+1]) for i in range(len(case.cuts))]
        require(result["resumed"] == [case.answer[i] for i in cuts], "wrong pick after more")
    check_hashes(result["prompt"], target_bytes(end), "next prompt")
    check_hashes(result["committed"], target_bytes(cursor), "next answer")
    if mode in ("plain", "copy"):
        require(not {"draft", "guesses", "confidence_bits", "pending"}.intersection(result), "unexpected drafter")
    if mode in ("fresh", "redhat"):
        # At most one single step after an early stop. Only committed features can lag.
        require(-1 <= result["pending"] < 512, "invalid drafter cursor before catch-up")
        check_hashes([result["draft"]], [3 * 2 * min(cursor, 1023) * 2048], "Red Hat KV")
        guesses = result["guesses"]
        require(len(guesses) == 7 and all(0 <= v < VOCAB for v in guesses), "bad proposal IDs")
        confidence = result["confidence_bits"]
        require(len(confidence) == 7 and all(0 <= v <= 0x3f800000 for v in confidence), "bad confidence")


def compare_states(case, gold, fresh, kept):
    require(fresh["mode"] == "fresh" and kept["mode"] in ("plain", "copy", "redhat"), "wrong modes")
    validate(case, gold, fresh)
    validate(case, gold, kept)
    fields = ["first", "ids", "cursor", "prompt", "committed"]
    if kept["mode"] == "redhat":
        fields.extend(["draft", "guesses", "confidence_bits"])
    for key in fields:
        require(fresh[key] == kept[key], f"{case.name} {kept['mode']} differs in {key}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("observer", type=Path)
    ap.add_argument("model", type=Path)
    ap.add_argument("case", choices=cases())
    ap.add_argument("mode", choices=("fresh", "plain", "copy", "redhat"))
    ap.add_argument("--gold", required=True, type=Path)
    ap.add_argument("--fresh", type=Path)
    ap.add_argument("--drafter", type=Path)
    ap.add_argument("--exact-room", action="store_true")
    args = ap.parse_args()
    require(os.environ.get("IX_RUN") and os.environ.get("IX_SCRATCH"), "use ixprobe")
    case = cases()[args.case]
    ref = json.loads(args.gold.read_text())
    require(ref["mode"] == "reference" and ref["case"] == case.name and ref["prompt_hash"] == fingerprint(case),
            "wrong plain run")
    ids = parse_ids([str(v) for v in ref["ids"]])
    validate_answer(case, ids)
    fresh = None
    if args.mode != "fresh":
        require(args.fresh, "missing --fresh comparison")
        fresh = json.loads(args.fresh.read_text())
        require(fresh["mode"] == "fresh", "expected fresh result")
        validate(case, ids, fresh)
    capacity = len(case.reread) + COUNT if args.exact_room else 16384
    scenario = dict(mode=args.mode, capacity=capacity, count=COUNT, expected=ids, prompt=case.prompt,
                    answer=case.answer, cuts=case.cuts, question=case.question)
    job = Path(os.environ["IX_SCRATCH"]) / "state.json"
    job.write_text(json.dumps(scenario))
    env = settings("redhat" if args.mode == "fresh" else args.mode, args.drafter)
    run = subprocess.run([args.observer, args.model, job], env=env, check=True,
                         text=True, stdout=subprocess.PIPE)
    require(run.stdout.startswith("STATE "), "missing observer result")
    result = json.loads(run.stdout[6:])
    require(result["mode"] == args.mode and result["capacity"] == capacity, "wrong observer settings")
    result.update(case=case.name, prompt_hash=fingerprint(case))
    print("RESULT", json.dumps(result, sort_keys=True, separators=(",", ":")), flush=True)
    validate(case, ids, result)
    if fresh is not None:
        compare_states(case, ids, fresh, result)


if __name__ == "__main__":
    main()
