# H6 precision lens: quantise drafter taps and measure error of token-specific part and of the RedHat fc output.
# usage: precision.py OUT.json trace1.npz [trace2.npz ...]   (CPU, numpy only; reads traces read-only)
import sys, json, numpy as np
sys.path.insert(0, "/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref")
from ixref.formats import Weights, bf, e4m3
F32 = np.float32
RH = "/Users/umang/models/Inkling-2-Mini-DFlash2-RedHat/model.safetensors"
TAPS = {"x0": (0, "partial_in"), "t04": (4, "partial_out"), "t22": (22, "partial_out"),
        "t40": (40, "partial_out"), "t41": (41, "partial_out"), "t46": (46, "partial_out"), "y": None}
RH_PARTS = ["x0", "t40", "t41", "t46", "y"]  # aux ids [0,41,42,47,48] -> engine taps (pilot caveat 2)
K_OUT = 8  # outlier dims kept in bf16

def load(path):
    d = np.load(path)
    out = {k: (d["y"] if v is None else d[f"{v[0]:02d}.{v[1]}"]).astype(F32) for k, v in TAPS.items()}
    return out, d["tokens"]

def q_int(x, scale, bits):
    m = 2 ** (bits - 1) - 1
    s = np.where(scale > 0, scale, 1).astype(F32)
    return (np.clip(np.round(x / s), -m, m) * s).astype(F32)

def q_fp8(x, scale):
    s = np.where(scale > 0, scale, 1).astype(F32)
    return (e4m3((x / s).astype(F32)) * s).astype(F32)

def amax_t(x, rows):  # per-tensor scale from the calibration rows (tokens >= 1)
    return np.abs(x[rows]).max()

def quantise(x, name, rows, odims, mu, chan=None):
    a_row = np.abs(x).max(-1, keepdims=True)
    if name == "bf16": return bf(x)
    if name == "fp8_tensor": return q_fp8(x, amax_t(x, rows) / 448)
    if name == "fp8_row": return q_fp8(x, a_row / 448)
    if name == "int8_tensor": return q_int(x, amax_t(x, rows) / 127, 8)
    if name == "int8_row": return q_int(x, a_row / 127, 8)
    if name == "int8_chan": return q_int(x, chan / 127, 8)  # static per-dim scale from other texts (clips)
    keep = np.zeros(x.shape[-1], bool); keep[odims] = True
    rest = np.where(keep, 0, x)
    if name == "int8_row_ok":
        q = q_int(rest, np.abs(rest).max(-1, keepdims=True) / 127, 8)
    elif name == "int4g32_row_ok":   # aggressive ring option: int4, group 32, bf16 outliers
        g = rest.reshape(len(x), -1, 32); q = q_int(g, np.abs(g).max(-1, keepdims=True) / 7, 4).reshape(x.shape)
    elif name == "mu_int8_row":      # shared bf16 mean (from other texts) + int8 per-row residual
        r = x - mu; q = q_int(r, np.abs(r).max(-1, keepdims=True) / 127, 8) + mu
        return q.astype(F32)
    return np.where(keep, bf(x), q).astype(F32)

QS = ["bf16", "fp8_tensor", "fp8_row", "int8_tensor", "int8_row", "int8_chan", "int8_row_ok", "mu_int8_row", "int4g32_row_ok"]

def calib(data, tag, k):
    others = [t for t in data if t != tag] or [tag]
    score = sum(np.abs(data[t][0][k][1:]).mean(0) for t in others)
    mu = bf(np.mean([data[t][0][k][1:].mean(0) for t in others], 0)).astype(F32)
    chan = np.max([np.abs(data[t][0][k][1:]).max(0) for t in others], 0).astype(F32)
    return np.argsort(-score)[:K_OUT], mu, chan

def nrm(a): return np.linalg.norm(a, axis=-1)

def rmsnorm(h, w): return h / np.sqrt((h * h).mean(-1, keepdims=True) + 1e-6) * w

def massive(x, rows):
    a = np.abs(x[rows]).mean(0); e = (x[rows] ** 2).sum(0); order = np.argsort(-a)
    mu = x[rows].mean(0); xc = x[rows] - mu
    rms = np.sqrt((x[rows] ** 2).mean())
    return {"top": order[:16].tolist(), "mean_abs_over_rms": (a[order[:8]] / rms).round(1).tolist(),
            "energy_share_top": {k: float(e[order[:k]].sum() / e.sum()) for k in (1, 4, 8, 16)},
            "centred_share_top8": float((xc[:, order[:8]] ** 2).sum() / (xc ** 2).sum()),
            "mean_share_top8": float((mu[order[:8]] ** 2).sum() / max((mu ** 2).sum(), 1e-30)),
            "mean_energy_frac": float((mu ** 2).sum() * len(xc) / (x[rows] ** 2).sum()),
            "sign_const_top8": [float(np.mean(np.sign(x[rows, d]) == np.sign(mu[d]))) for d in order[:8]],
            "bos_amax_ratio": float(np.abs(x).max() / np.abs(x[rows]).max())}

def main():
    out_path, paths = sys.argv[1], sys.argv[2:]
    W = Weights(RH)
    fc = W("fc.weight").astype(F32)   # [2304, 11520]
    hn = W("hidden_norm.weight").astype(F32)
    blocks = {p: fc[:, i * 2304:(i + 1) * 2304] for i, p in enumerate(RH_PARTS)}
    colnorm = {p: nrm(blocks[p].T) for p in RH_PARTS}
    data = {}
    for p in paths:
        tag = p.split("/")[-1].removesuffix(".npz"); taps, tok = load(p); data[tag] = (taps, tok)
    res = {"texts": {}, "fc_colnorm": {}}
    # massive dims and fc column norms at them
    for tag, (taps, tok) in data.items():
        rows = np.arange(1, len(tok))
        res["texts"][tag] = {"T": int(len(tok)), "tok0": int(tok[0]), "massive": {k: massive(x, rows) for k, x in taps.items()}}
    for p in RH_PARTS:
        cn = colnorm[p]; med = float(np.median(cn))
        tags = list(data)
        dims = sorted({d for t in tags for d in res["texts"][t]["massive"][p]["top"][:8]})
        res["fc_colnorm"][p] = {"median": med, "at_massive": {int(d): round(float(cn[d] / med), 3) for d in dims},
                                "top_cols": np.argsort(-cn)[:8].tolist(), "top_cols_over_med": (np.sort(cn)[::-1][:8] / med).round(2).tolist()}
    # quantisation errors
    for tag, (taps, tok) in data.items():
        rows = np.arange(1, len(tok)); others = [t for t in data if t != tag] or [tag]
        R = res["texts"][tag]; R["err"] = {}; R["fc"] = {}
        for k, x in taps.items():
            # outlier dims, mean and per-dim scale from the OTHER texts (calibration), own text if alone
            odims, mu, chan = calib(data, tag, k)
            xc = x[rows] - x[rows].mean(0)
            E = {}
            for qn in QS:
                q = quantise(x, qn, rows, odims, mu, chan); e = (q - x)[rows]
                E[qn] = {"rel_full": float(np.median(nrm(e) / nrm(x[rows]))),
                         "rel_centred": float(np.sqrt((e ** 2).sum() / (xc ** 2).sum())),
                         "rel_centred_tok_max": float((nrm(e) / nrm(xc)).max()),
                         "err_in_odims": float((e[:, odims] ** 2).sum() / max((e ** 2).sum(), 1e-30))}
                if k in blocks:
                    B = blocks[k]; z = x[rows] @ B.T; zc = z - z.mean(0); ez = e @ B.T
                    E[qn]["fc_part_rel_centred"] = float(np.sqrt((ez ** 2).sum() / (zc ** 2).sum()))
            R["err"][k] = E
            full = np.argsort(-sum(np.abs(data[t][0][k][1:]).mean(0) for t in others))
            R.setdefault("k_sweep", {})[k] = {}
            for kk in (0, 2, 4, 8, 16, 32, 64):
                e = (quantise(x, "int8_row_ok", rows, full[:kk], mu) - x)[rows]
                R["k_sweep"][k][kk] = float(np.sqrt((e ** 2).sum() / (xc ** 2).sum()))
            R["err"][k]["_odims"] = odims.tolist()
        # whole RedHat drafter input: all 5 parts quantised the same way -> fc -> hidden_norm
        f = np.concatenate([bf(taps[p]) for p in RH_PARTS], -1)  # ref rounds features to bf16
        h = f @ fc.T; hnn = rmsnorm(h, hn)
        hc = (h - h[rows].mean(0))[rows]; hnc = (hnn - hnn[rows].mean(0))[rows]
        for qn in QS:
            parts = []
            for p in RH_PARTS:
                od, mu, chan = calib(data, tag, p)
                parts.append(quantise(taps[p], qn, rows, od, mu, chan))
            hq = np.concatenate(parts, -1) @ fc.T; hqn = rmsnorm(hq, hn)
            dh, dn = (hq - h)[rows], (hqn - hnn)[rows]
            R["fc"][qn] = {"h_rel_centred": float(np.sqrt((dh ** 2).sum() / (hc ** 2).sum())),
                           "hn_rel_centred": float(np.sqrt((dn ** 2).sum() / (hnc ** 2).sum())),
                           "hn_rel_full_med": float(np.median(nrm(dn) / nrm(hnn[rows]))),
                           "hn_cos_min": float(((hqn * hnn).sum(-1) / nrm(hqn) / nrm(hnn))[rows].min())}
        R["h_mean_energy_frac"] = float(1 - (hc ** 2).sum() / (h[rows] ** 2).sum())
        # reference noise the drafter already sees: bf16 rounding of the normed fc output (engine stores k/v in bf16)
        R["hn_bf16_floor"] = float(np.sqrt(((bf(hnn) - hnn)[rows] ** 2).sum() / (hnc ** 2).sum()))
    json.dump(res, open(out_path, "w"), indent=1)

if __name__ == "__main__":
    main()
