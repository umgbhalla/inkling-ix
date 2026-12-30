# Massive dims and int8 error of the RedHat fc output h and hn = rmsnorm(h) (the one vector a folded ring would store).
# usage: precision_h.py trace.npz [...]
import sys, numpy as np
sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref"); sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/docs/walk/loop-states/findings/")
from ixref.formats import Weights, bf
from precision import load, RH, RH_PARTS, q_int, rmsnorm, F32
W = Weights(RH); fc = W("fc.weight").astype(F32); hw = W("hidden_norm.weight").astype(F32)
for p in sys.argv[1:]:
    taps, tok = load(p); rows = np.arange(1, len(tok))
    h = np.concatenate([bf(taps[k]) for k in RH_PARTS], -1) @ fc.T; hn = rmsnorm(h, hw)
    out = []
    for name, x in (("h", h), ("hn", hn)):
        a = np.abs(x[rows]).mean(0); o = np.argsort(-a); rms = np.sqrt((x[rows] ** 2).mean()); xc = x[rows] - x[rows].mean(0)
        def rc(q): e = (q - x)[rows]; return np.sqrt((e ** 2).sum() / (xc ** 2).sum())
        r8 = rc(q_int(x, np.abs(x).max(-1, keepdims=True) / 127, 8)); b = rc(bf(x))
        out.append(f"{name}: top4 {o[:4].tolist()} max mean|x|/rms {a[o[0]]/rms:.1f} bf16 {b:.4f} int8_row {r8:.3f}")
    print(p.split('/')[-1], " | ".join(out))
