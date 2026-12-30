# Aggregate precision.json -> markdown tables. usage: precision_tables.py precision.json
import sys, json, itertools, numpy as np
J = json.load(open(sys.argv[1])); T = J["texts"]; tags = list(T)
QS = ["fp8_tensor", "fp8_row", "int8_tensor", "int8_row", "int8_chan", "int8_row_ok", "mu_int8_row", "int4g32_row_ok"]
taps = list(T[tags[0]]["err"])
print("## rel error of the token-specific part, per tap (median over texts [min,max]); RedHat taps also fc-part error after /")
print("| tap | " + " | ".join(QS) + " |"); print("|---" * (len(QS) + 1) + "|")
for k in taps:
    cells = []
    for q in QS:
        a = np.array([T[t]["err"][k][q]["rel_centred"] for t in tags])
        s = f"{np.median(a):.3f} [{a.min():.3f},{a.max():.3f}]"
        if "fc_part_rel_centred" in T[tags[0]]["err"][k][q]:
            b = np.array([T[t]["err"][k][q]["fc_part_rel_centred"] for t in tags]); s += f" / {np.median(b):.3f}"
        cells.append(s)
    print(f"| {k} | " + " | ".join(cells) + " |")
print("\n## whole RedHat input -> fc -> hidden_norm: rel error of centred output, per text")
print("| text | T | " + " | ".join(QS) + " |"); print("|---" * (len(QS) + 2) + "|")
for t in tags:
    print(f"| {t} | {T[t]['T']} | " + " | ".join(f"{T[t]['fc'][q]['hn_rel_centred']:.3f}" for q in QS) + " |")
print("\nworst-token cos(hn_q, hn) min over texts: " + ", ".join(f"{q} {min(T[t]['fc'][q]['hn_cos_min'] for t in tags):.5f}" for q in QS))
print("\n## int8 per-tensor vs per-row vs row+outliers: worst single-token centred error (max over texts)")
for k in taps:
    print(k, ", ".join(f"{q} {max(T[t]['err'][k][q]['rel_centred_tok_max'] for t in tags):.3f}" for q in ("int8_tensor","int8_row","int8_row_ok","mu_int8_row")),
          "| share of int8_row error in the 8 outlier dims", f"{np.median([T[t]['err'][k]['int8_row']['err_in_odims'] for t in tags]):.3f}")
print("\n## massive dims (top-8 by mean |x|, tokens>=1)")
for k in taps:
    sets = [set(T[t]["massive"][k]["top"][:8]) for t in tags]
    inter = set.intersection(*sets); jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)] or [1]
    m = [T[t]["massive"][k] for t in tags]
    print(f"- {k}: in all texts {sorted(inter)} ({len(inter)}/8); mean pairwise Jaccard {np.mean(jac):.2f}; "
          f"top1 dim per text {[T[t]['massive'][k]['top'][0] for t in tags]}; top1 mean|x|/rms {np.median([a['mean_abs_over_rms'][0] for a in m]):.1f}; "
          f"energy top1/top8 {np.median([a['energy_share_top']['1'] for a in m]):.2f}/{np.median([a['energy_share_top']['8'] for a in m]):.2f}; "
          f"centred energy in top8 {np.median([a['centred_share_top8'] for a in m]):.3f}; mean-energy frac {np.median([a['mean_energy_frac'] for a in m]):.2f}; "
          f"sign constant top8 {np.median([np.mean(a['sign_const_top8']) for a in m]):.2f}; tok0 amax ratio max {max(a['bos_amax_ratio'] for a in m):.1f}")
allt = {}
for k in taps:
    for d in set.union(*[set(T[t]["massive"][k]["top"][:8]) for t in tags]): allt.setdefault(d, set()).add(k)
print("\ndims massive in >=3 taps:", {d: sorted(v) for d, v in sorted(allt.items(), key=lambda x: -len(x[1])) if len(v) >= 3})
print("\n## RedHat fc column norm at massive dims / median column norm")
for p, v in J["fc_colnorm"].items(): print(f"- {p}: median {v['median']:.2f}; at massive {v['at_massive']}; largest columns {v['top_cols'][:4]} at {v['top_cols_over_med'][:4]}")
print("\n## int8 per-row with K outlier dims in bf16 (K from other texts): rel centred error, median over texts")
print("| tap | " + " | ".join(f"K={k}" for k in T[tags[0]]["k_sweep"][taps[0]]) + " |"); print("|---" * 8 + "|")
for k in taps: print(f"| {k} | " + " | ".join(f"{np.median([T[t]['k_sweep'][k][kk] for t in tags]):.3f}" for kk in T[tags[0]]["k_sweep"][k]) + " |")
print("\nbf16 floor of hn (rel centred):", {t: round(T[t].get('hn_bf16_floor', float('nan')), 4) for t in tags})
print("\nh mean-energy frac per text:", {t: round(T[t]['h_mean_energy_frac'], 3) for t in tags})
