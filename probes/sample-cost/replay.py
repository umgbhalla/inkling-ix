#!/usr/bin/env python3
"""Replay sampling-cost dumps: verify stock/noisy picks, count kept guesses per round, price tok/s.
usage: replay.py DATA_DIR PROMPTS...
DATA_DIR has T0, T0.7, T1.0 subdirs with <stem>.{traj,cand,greedy,json}.
cand record per position: ids[7][16] u32, scoreA[7][16] f32, scoreB[7][16] f32, G[7][16] f32 (1792 B).
greedy record per position: stock ids[7] u32, conf[7] f32, B ids[7] u32 (84 B).
"""
import json, pathlib, struct, sys
import numpy as np

N = 128
# Instruct step costs for k guesses (k+1 checked tokens), C[k] in ms; C[0] plain.
C = (14.26, 20.48, 23.05, 25.23, 28.10, 30.41, 32.63, 35.29)
DRAFT_MS = 2.45
SEED = 12345

def read_cand(path, positions):
    d = path.read_bytes()
    assert len(d) == positions * 1792, (path, len(d), positions * 1792)
    out = []
    for i in range(positions):
        r = d[i*1792:(i+1)*1792]
        ids = np.frombuffer(r, dtype='<u4', count=112, offset=0).reshape(7, 16).copy()
        sa = np.frombuffer(r, dtype='<f4', count=112, offset=448).reshape(7, 16).copy()
        sb = np.frombuffer(r, dtype='<f4', count=112, offset=896).reshape(7, 16).copy()
        g = np.frombuffer(r, dtype='<f4', count=112, offset=1344).reshape(7, 16).copy()
        out.append((ids, sa, sb, g))
    return out

def read_greedy(path, positions):
    d = path.read_bytes()
    assert len(d) == positions * 84, (path, len(d), positions * 84)
    out = []
    for i in range(positions):
        r = d[i*84:(i+1)*84]
        a = list(np.frombuffer(r, dtype='<u4', count=7, offset=0))
        conf = np.frombuffer(r, dtype='<f4', count=7, offset=28).copy()
        b = list(np.frombuffer(r, dtype='<u4', count=7, offset=56))
        out.append((a, conf, b))
    return out

def argmax_first(v):
    return int(np.argmax(v))  # numpy argmax returns first max, like draft_pick

def argmax_noisy(ids, scores, g, T):
    invT = np.float32(1.0) / np.float32(T)
    best_i = 0
    best_v = np.float32(-np.inf)
    for i in range(16):
        v = np.float32(np.float32(np.float32(scores[i]) * invT) + np.float32(g[i]))
        if v > best_v or (v == best_v and int(ids[i]) < int(ids[best_i])):
            best_i, best_v = i, v
    return best_i

def simulate(traj, P, picks):
    # picks[idx][slot] -> guessed token id for anchor position n=P+idx (7 slots)
    n = P
    R = N - 1
    rounds = []
    while R > 0:
        k = min(7, R - 1)
        if k == 0:
            rounds.append(dict(k=0, kept=0, emitted=1, ms=C[0], tail=True, n=n))
            n += 1; R -= 1
            continue
        idx = n - P
        assert 0 <= idx < N - 1, (n, P, idx)
        g = picks[idx]
        m = 0
        while m < k and g[m] == traj[n + 1 + m]:
            m += 1
        ms = DRAFT_MS + C[k]
        rounds.append(dict(k=k, kept=m, emitted=1 + m, ms=ms, tail=(k < 7), n=n))
        n += 1 + m
        R -= 1 + m
    return rounds

def load_prompt(data_dir, stem):
    dirs = {}
    for Tlabel in ('T0', 'T0.7', 'T1.0'):
        d = data_dir / Tlabel
        meta = json.loads((d / f'{stem}.json').read_text())
        P, Ng = meta['prompt_tokens'], meta['generated']
        wantT = {'T0': 0.0, 'T0.7': 0.7, 'T1.0': 1.0}[Tlabel]
        if Ng != N or meta['seed'] != SEED or abs(float(meta['T']) - wantT) > 1e-6:
            raise SystemExit(f'{stem} {Tlabel}: metadata mismatch T={meta["T"]} seed={meta["seed"]} N={Ng}')
        if meta['nonfinite_scores'] != 0 or meta['noise_mismatch'] != 0:
            raise SystemExit(f'{stem} {Tlabel}: nonfinite={meta["nonfinite_scores"]} noise_mismatch={meta["noise_mismatch"]}')
        if Tlabel == 'T0' and meta['sample_ne_greedy'] != 0:
            raise SystemExit(f'{stem} T0: sampled differs from greedy {meta["sample_ne_greedy"]}')
        traj = np.frombuffer((d / f'{stem}.traj').read_bytes(), dtype='<u4').copy()
        assert len(traj) == P + N
        pos = N - 1
        cand = read_cand(d / f'{stem}.cand', pos)
        greedy = read_greedy(d / f'{stem}.greedy', pos)
        # Verify stock A and noisy B picks from dumped scores/G.
        badA = badB = 0
        picksA, picksB = [], []
        cov = [0] * 7; matchA = [0] * 7; matchB = [0] * 7; presentN = [0] * 7
        for i in range(pos):
            ids, sa, sb, g = cand[i]
            a, conf, b = greedy[i]
            if not (np.all(np.isfinite(sa)) and np.all(np.isfinite(sb)) and np.all(np.isfinite(g))):
                raise SystemExit(f'{stem} {Tlabel} pos {i}: nonfinite candidate score/G')
            for j in range(7):
                if ids[j][argmax_first(sa[j])] != a[j]:
                    badA += 1
                if Tlabel == 'T0':
                    if b[j] != a[j]:
                        badB += 1
                else:
                    Tval = {'T0.7': 0.7, 'T1.0': 1.0}[Tlabel]
                    kk = argmax_noisy(ids[j], sb[j], g[j], Tval)
                    if ids[j][kk] != b[j]:
                        badB += 1
            picksA.append(a)
            picksB.append(a if Tlabel == 'T0' else b)
            # slot-0 shortlist coverage and conditional match (first guess)
            for j in range(7):
                if i + j < pos:
                    target = int(traj[P + i + 1 + j])
                    pres = bool(np.any(ids[j] == target))
                    if j == 0:
                        cov[0] += int(pres); presentN[0] += 1
                        if pres:
                            matchA[0] += int(a[0] == target)
                            matchB[0] += int((a[0] if Tlabel == 'T0' else b[0]) == target)
        if badA or badB:
            raise SystemExit(f'{stem} {Tlabel}: pick verification failed badA={badA} badB={badB}')
        dirs[Tlabel] = dict(meta=meta, traj=traj, picksA=picksA, picksB=picksB, P=P,
                            cov0=cov[0]/presentN[0], matchA0=matchA[0]/max(cov[0],1),
                            matchB0=matchB[0]/max(cov[0],1), presentN=presentN[0])
    return dirs

def summarize(rounds):
    full = [r for r in rounds if not r['tail']]
    tails = [r for r in rounds if r['tail']]
    tok = sum(r['emitted'] for r in rounds)
    ms = sum(r['ms'] for r in rounds)
    return dict(rounds=len(rounds), full=len(full), tails=len(tails),
                kept_full=(sum(r['kept'] for r in full)/len(full) if full else 0.0),
                kept_all=(sum(r['kept'] for r in rounds)/len(rounds) if rounds else 0.0),
                tokens_per_full=(sum(r['emitted'] for r in full)/len(full) if full else 0.0),
                tail_kept=(sum(r['kept'] for r in tails)/len(tails) if tails else 0.0),
                tok_s=(1000.0 * tok / ms if ms else 0.0), tok=tok, ms=ms)

if __name__ == '__main__':
    data = pathlib.Path(sys.argv[1]); stems = sys.argv[2:]
    allres = {}
    for stem in stems:
        d = load_prompt(data, stem)
        print(f'== {stem} P={d["T0"]["P"]} T0 diff={d["T0"]["meta"]["sample_ne_greedy"]} nonfinite={d["T0"]["meta"]["nonfinite_scores"]} noiseMismatch={d["T0"]["meta"]["noise_mismatch"]}')
        for Tlabel in ('T0', 'T0.7', 'T1.0'):
            x = d[Tlabel]
            for way, picks in (('A', x['picksA']), ('B', x['picksB'])):
                s = summarize(simulate(x['traj'], x['P'], picks))
                allres[(stem, Tlabel, way)] = s
                print(f"  {Tlabel:4s} {way} rounds={s['rounds']} full={s['full']} kept/full={s['kept_full']:.3f} tok/full={s['tokens_per_full']:.3f} tail={s['tails']} tail_kept={s['tail_kept']:.2f} tok/s={s['tok_s']:.1f} cov0={x['cov0']:.3f} P(match|present) A={x['matchA0']:.3f} B={x['matchB0']:.3f} noise={x['meta']['noise_mismatch']} diff={x['meta']['sample_ne_greedy']}")
    print('== MEANS over prompts')
    for Tlabel in ('T0', 'T0.7', 'T1.0'):
        for way in ('A', 'B'):
            rows = [allres[(s, Tlabel, way)] for s in stems]
            print(f"  {Tlabel:4s} {way} kept/full={np.mean([r['kept_full'] for r in rows]):.3f} tok/full={np.mean([r['tokens_per_full'] for r in rows]):.3f} tok/s={np.mean([r['tok_s'] for r in rows]):.1f}")
    print('== PAIRED per-prompt tok/s gains vs T0')
    for way in ('A', 'B'):
        for Tlabel in ('T0.7', 'T1.0'):
            ds = [100*(allres[(s,Tlabel,way)]['tok_s']/allres[(s,'T0',way)]['tok_s']-1) for s in stems]
            print(f"  {way} {Tlabel}: mean {np.mean(ds):+.1f}% range {min(ds):+.1f}..{max(ds):+.1f}  " + ' '.join(f'{s}:{v:+.0f}' for s,v in zip(stems,ds)))
