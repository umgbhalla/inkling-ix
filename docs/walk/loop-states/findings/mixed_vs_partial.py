"""H5 mixed-vs-partial: AttnRes-mixed inputs vs the raw partial taps the DFlash2 drafters read.
usage: python -I mixed_vs_partial.py OUT_PREFIX TAG=path.npz [TAG=path.npz ...]
Read-only on traces and weights. numpy only; CPU light (n ~ 300 tokens, dual ridge)."""
import sys, json, numpy as np
sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref")
from ixref.formats import Weights
from ixref import ops

WPATH = "/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
w = Weights(WPATH)
q = lambda l: w(f"model.llm.attn_res.attn_queries.{l - 1}")
E = lambda d, v, n: d[f"{v:02d}.{n}"].astype(np.float32)

def rms(x): return np.sqrt((x.astype(np.float64) ** 2).mean(-1))
def cos(a, b): a, b = a.astype(np.float64), b.astype(np.float64); return (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
def rel(a, b): return np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)

def mix_weights(sources, query):
    """softmax weights of ops.attn_res per source, [n_src, T]"""
    x = np.stack(sources); r = ops.rstd(x)
    logit = (x @ (query / np.sqrt(np.float32(query.size))))[..., None] * r
    e = np.exp(logit - logit.max(0)); return (e / e.sum(0))[..., 0]

def load(path):
    d = np.load(path)
    T = len(d["tokens"])
    x0 = E(d, 0, "partial_in"); B1 = E(d, 5, "partial_out")
    B2_2 = E(d, 35, "partial_out"); B3_2 = E(d, 41, "partial_out")
    s = {"tokens": d["tokens"], "x0": x0, "y": d["y"].astype(np.float32)}
    # partial taps (what sglang/vLLM capture and engine/ref feed)
    s["P5"], s["P23"], s["P41"] = E(d, 5, "partial_in"), E(d, 23, "partial_in"), E(d, 41, "partial_in")
    s["P42"], s["P47"] = E(d, 42, "partial_in"), E(d, 47, "partial_in")   # RedHat: B3^2, coda L18-22 sum
    srcs = {5: [x0, s["P5"]], 23: [x0, B1, s["P23"]], 41: [x0, B1, B2_2, s["P41"]], 47: [x0, B1, B2_2, B3_2, s["P47"]],
            42: [x0, B1, B2_2, s["P42"]]}
    chk, wts = {}, {}
    for v, l in ((5, 5), (23, 11), (41, 17), (47, 23), (42, 18)):
        Q = q(l); Q2 = np.atleast_2d(Q)
        pre = ops.attn_res(srcs[v], Q2)            # pre-controller AttnRes mix(es)
        pre = pre if len(pre) == 3 else pre * 3
        for j, nm in enumerate("qkv"):
            s[f"M{v}{nm}"] = pre[j]                     # recomputed pre-controller mix
            s[f"T{v}{nm}"] = E(d, v, f"in_{nm}")        # traced attention input (post-controller in passes 1-2)
            chk[f"{v}{nm}"] = dict(rel_pre_vs_trace=float(np.median(rel(pre[j], s[f"T{v}{nm}"])[1:])),
                                   cos_pre_vs_trace=float(np.median(cos(pre[j], s[f"T{v}{nm}"])[1:])),
                                   cos_mix_vs_partial=float(np.median(cos(pre[j], srcs[v][-1])[1:])),
                                   cos_mix_vs_x0=float(np.median(cos(pre[j], x0)[1:])),
                                   rms_mix=float(np.median(rms(pre[j])[1:])), rms_partial=float(np.median(rms(srcs[v][-1])[1:])))
            wts[f"{v}{nm}"] = [float(np.median(a[1:])) for a in mix_weights(srcs[v], Q2[min(j, len(Q2) - 1)])]
    return s, chk, wts

def ridge_eval(groups, feat, target_fn, lams=(1e1, 1e2, 1e3, 1e4, 1e5)):
    """leave-one-text-out dual ridge, per-dim z-score from train, lambda chosen by inner LOTO (MSE).
    groups: list of dict states. feat(s)->X [T,D], target_fn(s)->(Y [T,K], rowmask). Returns per held-out text metrics."""
    data = []
    for s in groups:
        X = feat(s).astype(np.float64); Y, m = target_fn(s)
        m = m.copy(); m[0] = False  # drop token 0 (sink / BOS)
        data.append((X[m], Y[m].astype(np.float64), np.nonzero(m)[0]))
    def fit_pred(tr, te, lam_list):
        Xtr = np.concatenate([data[i][0] for i in tr]); Ytr = np.concatenate([data[i][1] for i in tr])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; ym = Ytr.mean(0)
        Z = (Xtr - mu) / sd; K = Z @ Z.T; ev, U = np.linalg.eigh(K); UtY = U.T @ (Ytr - ym)
        Zte = (data[te][0] - mu) / sd; Kte = Zte @ Z.T
        return [Kte @ (U @ (UtY / (ev + lam)[:, None])) + ym for lam in lam_list]
    out = []
    for h in range(len(data)):
        tr = [i for i in range(len(data)) if i != h]
        err = np.zeros(len(lams))
        for g in tr:
            inner = [i for i in tr if i != g]
            for k, P in enumerate(fit_pred(inner, g, lams)): err[k] += ((P - data[g][1]) ** 2).sum()
        lam = lams[int(err.argmin())]
        P = fit_pred(tr, h, [lam])[0]; Yt = data[h][1]
        Ytr = np.concatenate([data[i][1] for i in tr])
        r2 = 1 - ((P - Yt) ** 2).sum() / ((Yt - Ytr.mean(0)) ** 2).sum()
        out.append(dict(r2=float(r2), cos=float(np.median(cos(P, Yt))), lam=lam, P=P, rows=data[h][2]))
    return out

def main():
    prefix = sys.argv[1]
    texts = [a.split("=", 1) for a in sys.argv[2:]]
    S, report = {}, {"check": {}, "weights": {}}
    for tag, p in texts:
        S[tag], report["check"][tag], report["weights"][tag] = load(p)
    tags = [t for t, _ in texts]
    groups = [S[t] for t in tags]
    # candidate set for token retrieval: union of tokens of all texts; vectors = normed embeddings x0
    cand_ids, cand_vec = {}, []
    for s in groups:
        for t, tok in enumerate(s["tokens"]):
            if int(tok) not in cand_ids: cand_ids[int(tok)] = len(cand_vec); cand_vec.append(s["x0"][t])
    C = np.array(cand_vec, np.float64); C /= np.linalg.norm(C, axis=1, keepdims=True)
    def fut(k):  # target: normed embedding of token t+k
        def f(s):
            T = len(s["tokens"]); Y = np.zeros_like(s["x0"]); m = np.zeros(T, bool)
            Y[: T - k] = s["x0"][k:]; m[: T - k] = True; return Y, m
        return f
    def ytarget(s): return s["y"], np.ones(len(s["tokens"]), bool)
    cat = lambda *ks: (lambda s: np.concatenate([s[k] for k in ks], -1))
    FEATS = {
        # single taps: partial vs recomputed mix vs traced (post-controller) attention input
        "P5": cat("P5"), "M5q": cat("M5q"), "x0+P5": cat("x0", "P5"),
        "P23": cat("P23"), "M23q": cat("M23q"), "T23q": cat("T23q"), "T23v": cat("T23v"),
        "P41": cat("P41"), "M41q": cat("M41q"), "T41q": cat("T41q"), "T41v": cat("T41v"),
        "P47": cat("P47"), "M47q": cat("M47q"), "P42": cat("P42"), "M42q": cat("M42q"), "x0": cat("x0"),
        # drafter-shaped stacks (no y): incoai partial taps vs mixed taps; RedHat partial
        "inc_partial": cat("P5", "P23", "P41"), "inc_mixedq": cat("M5q", "M23q", "M41q"),
        "inc_partial+x0": cat("x0", "P5", "P23", "P41"),
        "rh_partial": cat("x0", "P41", "P42", "P47"), "rh_mixedq": cat("x0", "M41q", "M42q", "M47q"),
        # with y (what the drafters actually get)
        "y": cat("y"), "inc_partial+y": cat("P5", "P23", "P41", "y"), "inc_mixedq+y": cat("M5q", "M23q", "M41q", "y"),
        "inc_partial+x0+y": cat("x0", "P5", "P23", "P41", "y"),
        "rh_partial+y": cat("x0", "P41", "P42", "P47", "y"), "rh_mixedq+y": cat("x0", "M41q", "M42q", "M47q", "y"),
    }
    TARGETS = {"y": ytarget, **{f"tok+{k}": fut(k) for k in (1, 2, 3, 4)}}
    res = {}
    for fn, f in FEATS.items():
        for tn, tf in TARGETS.items():
            if tn == "y" and "y" in fn and fn != "y": continue
            if fn == "y" and tn == "y": continue
            r = ridge_eval(groups, f, tf)
            row = {"r2": [o["r2"] for o in r]}
            if tn.startswith("tok"):
                k = int(tn[4:]); acc = []
                for s, o in zip(groups, r):
                    P = o["P"] / np.linalg.norm(o["P"], axis=1, keepdims=True)
                    truth = np.array([cand_ids[int(s["tokens"][t + k])] for t in o["rows"]])
                    acc.append(float(((P @ C.T).argmax(1) == truth).mean()))
                row["acc"] = acc
            res[f"{fn}|{tn}"] = row
            print(fn, tn, "r2", np.round(row["r2"], 3).tolist(), "acc", np.round(row.get("acc", []), 3).tolist(), flush=True)
    report["probe"] = res; report["tags"] = tags; report["n_cand"] = len(C)
    report["n_tokens"] = {t: int(len(S[t]["tokens"])) for t in tags}
    json.dump(report, open(prefix + ".json", "w"), indent=1)
    print(json.dumps({"check": report["check"], "weights": report["weights"]}, indent=0)[:6000])

if __name__ == "__main__":
    main()
