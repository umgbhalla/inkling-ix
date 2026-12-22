"""Replay decoding on policy.py's output with a cost per step. usage: policy_sim.py OUT.npz DRAFTER_MS

A step with k drafts costs STEP[k] ms. Drafting costs DRAFTER_MS before k is known. Confidence is calibrated on the
other texts, never on the one being replayed.
"""
import sys

import numpy as np

d = np.load(sys.argv[1])
draft_ms = float(sys.argv[2])
STEP = np.array([15.1, 20.9, 25.3, 29.0, 32.3, 36.4, 39.2, 42.0])  # GPU ms for 1..8 tokens, steps.swift; 7 tokens interpolated
names = [k[:-5] for k in d.files if k.endswith("_conf")]
EDGES = np.array([0, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, .98, 1.01])


def calibrate(skip):
    hit, seen = np.ones(len(EDGES) - 1), np.full(len(EDGES) - 1, 2.0)
    for m in names:
        if m != skip:
            for c, g in zip(d[m + "_conf"], d[m + "_good"]):
                for j in range(min(g + 1, 7)):  # slot j is judged only while all before it were right
                    b = np.searchsorted(EDGES, c[j], "right") - 1
                    seen[b] += 1
                    hit[b] += j < g
    return hit / seen


def replay(name, policy):
    conf, good, table = d[name + "_conf"], d[name + "_good"], calibrate(name)
    i, ms, rest, recent = 0, 0.0, 0, 1.0
    slot, plan = np.full(7, 0.6), 3
    while i < len(good):
        if policy == "none" or rest > 0:
            ms, i, rest = ms + STEP[0], i + 1, rest - 1
            continue
        p = table[np.searchsorted(EDGES, conf[i], "right") - 1]
        gain = 1 + np.concatenate([[0], np.cumsum(np.cumprod(p))])
        if policy == "seven":
            k = 7
        elif policy == "oracle":
            k = good[i]
        elif policy in ("ahead", "ahead+"):  # length fixed before drafting, from recent hits
            k = plan
        else:
            # best tokens per ms, counting that a token costs STEP[0] elsewhere
            k = int(np.argmax(gain * STEP[0] - STEP))
        right = good[i]
        kept = min(k, right)
        ms, i = ms + draft_ms + STEP[k], i + kept + 1
        if policy.startswith("ahead"):
            for j in range(min(k, right + 1)):
                slot[j] += 0.15 * ((j < right) - slot[j])
            worth = (1 + np.concatenate([[0], np.cumsum(np.cumprod(slot))])) * STEP[0] - STEP - draft_ms
            plan = 1 + int(np.argmax(worth[1:]))
            if policy == "ahead+" and worth[plan] < 0:
                rest, slot = 12, np.maximum(slot, 0.6)
        if policy == "switch":
            saved = (kept + 1) * STEP[0] - STEP[k] - draft_ms
            recent = 0.7 * recent + 0.3 * saved
            if recent < 0:
                rest, recent = 12, 1.0
    return 1000 * len(good) / ms


print("policy  " + " ".join(f"{n:>6}" for n in names) + "   mean ms/token -> tok/s")
for policy in ["none", "seven", "adapt", "switch", "ahead", "ahead+", "oracle"]:
    r = np.array([replay(n, policy) for n in names])
    print(f"{policy:7} " + " ".join(f"{x:6.1f}" for x in r) + f"   {1 / np.mean(1 / r):.1f}")
