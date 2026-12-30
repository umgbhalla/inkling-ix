"""Summarise drafter_feed_*.json and mixed_vs_partial_out.json into the tables of mixed-vs-partial.md."""
import json, sys, numpy as np
F = "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/docs/walk/loop-states/findings/"
for name in ("incoai", "redhat"):
    r = json.load(open(F + f"drafter_feed_{name}.json"))
    tags = sorted({k.split("|")[0] for k in r}); vs = list(dict.fromkeys(k.split("|")[1] for k in r))
    print(f"## {name}: run_vs_greedy per text, pooled (anchor-weighted) run_vs_greedy / run_vs_text / g1 / g2")
    base = {t: r[f"{t}|partial (upstream)"] for t in tags}
    for v in vs:
        rows = [r[f"{t}|{v}"] for t in tags]; n = np.array([x["anchors"] for x in rows])
        pool = lambda key, j=None: float((np.array([x[key] if j is None else x[key][j] for x in rows]) * n).sum() / n.sum())
        wins = sum(r[f"{t}|{v}"]["run_vs_greedy"] < base[t]["run_vs_greedy"] for t in tags)
        print(f"{v:24s} " + " ".join(f"{t}:{r[f'{t}|{v}']['run_vs_greedy']:.2f}" for t in tags) +
              f" | pooled rg {pool('run_vs_greedy'):.3f} rt {pool('run_vs_text'):.3f} g1 {pool('slot_vs_greedy', 0):.3f} g2 {pool('slot_vs_greedy', 1):.3f} g3 {pool('slot_vs_greedy', 2):.3f} | partial better on {wins}/{len(tags)}")
p = json.load(open(F + "mixed_vs_partial_out.json"))["probe"]
print("## ridge probes (LOTO over 6 texts): mean over texts; y target R2; tok+1 acc / tok+2 acc")
feats = list(dict.fromkeys(k.split("|")[0] for k in p))
for f in feats:
    g = lambda t, m: np.mean(p[f"{f}|{t}"][m]) if f"{f}|{t}" in p else float("nan")
    print(f"{f:18s} yR2 {g('y','r2'):.3f}  tok1 R2 {g('tok+1','r2'):.3f} acc {g('tok+1','acc'):.3f}  tok2 acc {g('tok+2','acc'):.3f}  tok3 acc {g('tok+3','acc'):.3f}  tok4 acc {g('tok+4','acc'):.3f}")
