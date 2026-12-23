"""Geometry of six Inkling-2-Mini LoRA adapters. CPU only. Reads safetensors, writes a tidy CSV.
usage: exp-geometry.py part <hf dir> <base safetensors> <work dir> <first layer> <end layer>   (run in parts, each a few minutes)
       exp-geometry.py join <work dir> <out csv> <summary json>
Change of adapter i in one module: D_i = 2 B_i A_i (alpha 64 / rank 32). Kept as P_i K_i Q_i^T with a 32x32 core.
"""
import sys, json, csv, struct, mmap, itertools, time
import numpy as np
from safetensors import safe_open
MODE = sys.argv[1]
N = ['pi', 'opencode', 'hermes', 'codex', 'omp', 'dsh']
M = {'q': 'wq_du', 'k': 'wk_dv', 'v': 'wv_dv', 'o': 'wo_ud'}
R, T = 32, 8
rng = np.random.default_rng(0)
G = np.zeros((24, 4, 6, 6)); BW = np.zeros((24, 4)); rows = []
Gn = {k: np.zeros((T, 24, 4, 6, 6)) for k in ('independent', 'sharedA_randomout', 'sharedA_scrambled')}
pairs = list(itertools.combinations(range(6), 2))
def part(HF, BASE, WORK, L0, L1):
  L0, L1 = int(L0), int(L1); rng = np.random.default_rng(L0)
  f = open(BASE, 'rb'); mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
  n0 = struct.unpack('<Q', mm[:8])[0]; H = json.loads(mm[8:8 + n0])

  def base(l, m):
      t = H[f'model.llm.layers.{l}.attn.{M[m]}.weight']; assert t['dtype'] == 'BF16'
      a, b = t['data_offsets']
      return (np.frombuffer(mm, '<u2', (b - a) // 2, 8 + n0 + a).astype(np.uint32) << 16).view(np.float32).reshape(t['shape'])

  def bf(x):  # nearest-even float32 -> bfloat16, kept as float32
      u = np.ascontiguousarray(x, np.float32).view(np.uint32)
      return ((u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)

  S = {n: safe_open(f'{HF}/{n}/adapter_model.safetensors', 'np') for n in N}
  def ab(n, l, m):
      p = f'base_model.model.model.llm.layers.{l}.attn.{M[m]}.lora_'
      return S[n].get_tensor(p + 'A.weight').astype(np.float64), S[n].get_tensor(p + 'B.weight').astype(np.float64)
  orth = lambda d, r=R: np.linalg.qr(rng.standard_normal((d, r)))[0]
  def put(l, m, a, b, metric, val, null='', nm='', sd=''):
      rows.append([l, 'looped' if 6 <= l < 18 else 'other', m, a, b, metric, val, null, nm, sd])
  t0 = time.time()
  gram = lambda F: F.T @ F  # all 36 inner products at once, from stacked factors
  def inner(left, right):  # D_i = left_i right_i^T
      a, b = gram(np.hstack(left)), gram(np.hstack(right))
      return (a * b).reshape(6, R, 6, R).sum((1, 3))
  for l in range(L0, L1):
      for mi, m in enumerate(M):
          W = base(l, m); wf = float(np.sqrt((W.astype(np.float64) ** 2).sum())); BW[l, mi] = wf
          x = rng.standard_normal(W.shape[1]).astype(np.float32)
          for _ in range(60): x = W.T @ (W @ x); x /= np.linalg.norm(x)
          w2 = float(np.linalg.norm(W @ x))
          X = [ab(n, l, m) for n in N]
          put(l, m, 'base', '', 'base_fro', wf); put(l, m, 'base', '', 'base_spec', w2)
          P, K, Q, U, s, V = [], [], [], [], [], []
          for i, (A, B) in enumerate(X):
              q, r = np.linalg.qr(A.T); p, t = np.linalg.qr(B); k = 2 * t @ r.T
              u, sv, vt = np.linalg.svd(k)
              P.append(p); K.append(k); Q.append(q); U.append(p @ u); s.append(sv); V.append(q @ vt.T)
              e = sv ** 2; pr = e / e.sum(); fro = np.sqrt(e.sum())
              put(l, m, N[i], '', 'delta_fro', fro); put(l, m, N[i], '', 'rel_fro', fro / wf)
              put(l, m, N[i], '', 'rel_spec', sv[0] / w2)
              put(l, m, N[i], '', 'rel_on_same_inputs', fro / np.linalg.norm(W @ q.astype(np.float32)))
              en = [(lambda z: z.sum() ** 2 / (z ** 2).sum())(np.linalg.svd(2 * rng.standard_normal(B.shape) @ r.T, compute_uv=False) ** 2) for _ in range(3)]
              put(l, m, N[i], '', 'effrank_participation', 1 / (pr ** 2).sum(), 'gaussian B, real A', np.mean(en), np.std(en))
              put(l, m, N[i], '', 'effrank_entropy', np.exp(-(pr * np.log(pr)).sum()))
              put(l, m, N[i], '', 'stable_rank', e.sum() / e[0])
              put(l, m, N[i], '', 'rank_for_90pct_energy', int(np.searchsorted(np.cumsum(pr), .9) + 1))
              put(l, m, N[i], '', 'B_rms', np.sqrt((B ** 2).mean()))
              D = (2 * B @ A).astype(np.float32); E = bf(W + D) - W  # what a bf16 merge really stores
              put(l, m, N[i], '', 'bf16_merge_error_over_delta', float(np.linalg.norm(E - D) / fro))
              put(l, m, N[i], '', 'bf16_merge_kept_along_delta', float((E.astype(np.float64) * D).sum() / fro ** 2))
              put(l, m, N[i], '', 'bf16_merge_entries_changed', float((E != 0).mean()))
          d, n = W.shape
          for t in range(T):
              ui = [orth(d) * s[i] for i in range(6)]
              Gn['independent'][t, l, mi] = inner(ui, [orth(n) for _ in N])
              Gn['sharedA_randomout'][t, l, mi] = inner(ui, V)
              # B_i Rot_i A_i : same output subspace, input-output pairing scrambled
              Gn['sharedA_scrambled'][t, l, mi] = inner([2 * B @ orth(R) for _, B in X], [A.T for A, _ in X])
          G[l, mi] = inner([2 * B for _, B in X], [A.T for A, _ in X])
          fr = np.sqrt(np.diag(G[l, mi]))
          for i, j in pairs:
              z = Gn['sharedA_randomout'][:, l, mi, i, j] / fr[i] / fr[j]
              put(l, m, N[i], N[j], 'cos_delta', G[l, mi, i, j] / fr[i] / fr[j], 'shared A, random output', z.mean(), z.std())
              Ai, Aj = X[i][0], X[j][0]
              put(l, m, N[i], N[j], 'cos_rawA', (Ai * Aj).sum() / np.linalg.norm(Ai) / np.linalg.norm(Aj), 'independent init', 0, 1 / np.sqrt(Ai.size))
              put(l, m, N[i], N[j], 'input_overlap_32', ((Q[i].T @ Q[j]) ** 2).sum() / R, 'random subspace', R / n, '')
              put(l, m, N[i], N[j], 'output_overlap_32', ((P[i].T @ P[j]) ** 2).sum() / R, 'random subspace', R / d, '')
              put(l, m, N[i], N[j], 'output_overlap_top4', ((U[i][:, :4].T @ U[j][:, :4]) ** 2).sum() / 4, 'random subspace', 4 / d, '')
              put(l, m, N[i], N[j], 'input_overlap_top4', ((V[i][:, :4].T @ V[j][:, :4]) ** 2).sum() / 4, 'random inside the shared 32', 4 / R, '')
              put(l, m, N[i], N[j], 'output_energy_in_other', .5 * (((P[j].T @ (U[i] * s[i])) ** 2).sum() / fr[i] ** 2 + ((P[i].T @ (U[j] * s[j])) ** 2).sum() / fr[j] ** 2), 'random subspace', R / d, '')
          for i in range(6):
              o = [j for j in range(6) if j != i]
              u, sv, _ = np.linalg.svd(np.hstack([P[j] @ K[j] / fr[j] for j in o]), full_matrices=False)
              Y = U[i] * s[i] / fr[i]
              for k in (8, 32, 160): put(l, m, N[i], 'other five', f'loo_output_energy_top{k}', ((u[:, :k].T @ Y) ** 2).sum(), 'random subspace', k / d, '')
          # sum of all six: how well does one rank-r adapter hold it
          L = np.hstack([P[j] @ K[j] for j in range(6)]); q, r = np.linalg.qr(np.hstack(Q))
          e = np.linalg.eigvalsh(gram(L @ r.T))[::-1]
          Ln = np.hstack([orth(d) * s[j] for j in range(6)]); q2, r2 = np.linalg.qr(np.hstack([orth(n) for _ in N]))
          e2 = np.linalg.eigvalsh(gram(Ln @ r2.T))[::-1]
          for k in (32, 64): put(l, m, 'sum of six', '', f'sum_energy_in_rank{k}', e[:k].sum() / e.sum(), 'independent A and B, same spectra', e2[:k].sum() / e2.sum(), '')
          # refit all six onto one common A (their mean): D_i ~ B'_i A_mean, energy kept
          qm = np.linalg.qr(np.mean([A for A, _ in X], 0).T)[0]
          for i in range(6): put(l, m, N[i], '', 'energy_kept_on_common_A', ((K[i] @ (Q[i].T @ qm)) ** 2).sum() / fr[i] ** 2, 'random subspace', R / n, '')
          put(l, m, 'sum of six', '', 'sum_rel_fro', np.sqrt(e.sum()) / wf)
      print(l, round(time.time() - t0), flush=True)
  np.savez(f'{WORK}/p{L0:02}.npz', G=G, BW=BW, L=np.arange(L0, L1), **Gn)
  json.dump(rows, open(f'{WORK}/p{L0:02}.json', 'w'), default=float)

if MODE == 'part': part(*sys.argv[2:]); sys.exit()
WORK, OUT, SUM = sys.argv[2:]
import glob
for p in sorted(glob.glob(WORK + '/p*.npz')):
    z = np.load(p); L = z['L']; G[L] = z['G'][L]; BW[L] = z['BW'][L]
    for k in Gn: Gn[k][:, L] = z[k][:, L]
    rows += json.load(open(p[:-3] + 'json'))
assert (BW > 0).all()
with open(OUT, 'w', newline='') as g:
    w = csv.writer(g); w.writerow('layer group module adapter_a adapter_b metric value null_model null_mean null_sd'.split()); w.writerows([[f'{c:.6g}' if isinstance(c, float) else c for c in r] for r in rows])
# ---- totals
core = np.array([6 <= l < 18 for l in range(24)]); g3 = np.where(core, 3, 1)
def cosm(g): return g / np.sqrt(np.outer(np.diag(g), np.diag(g)))
def factor(c):  # one shared direction with loadings a: fit off-diagonal c_ij = a_i a_j
    a = np.full(6, np.sqrt(max(c[~np.eye(6, dtype=bool)].mean(), 1e-9)))
    for _ in range(500):
        for i in range(6):
            o = np.arange(6) != i; a[i] = (c[i, o] @ a[o]) / (a[o] @ a[o])
    return a
def r2(c): return [float(c[i, o] @ np.linalg.solve(c[np.ix_(o, o)], c[o, i])) for i in range(6) for o in [np.arange(6) != i]]
off = ~np.eye(6, dtype=bool); res = {}
def describe(g):
    c = cosm(g); a = factor(c); fit = np.outer(a, a)
    return dict(cos=c.round(5).tolist(), mean_cos=c[off].mean(), min_cos=c[off].min(), max_cos=c[off].max(), shared_energy=(a ** 2).tolist(), shared_mean=(a ** 2).mean(),
                factor_resid_rms=float(np.sqrt(((c - fit)[off] ** 2).mean())), loo_r2=r2(c), sum_over_quadrature=float(np.sqrt(g.sum() / np.trace(g))))
sel = {'all': np.ones(24, bool), 'looped': core, 'other': ~core}
for k, z in sel.items():
    res[k] = describe(G[z].sum((0, 1))); res[k]['rel_fro'] = (np.sqrt(np.diag(G[z].sum((0, 1)))) / np.sqrt((BW[z] ** 2).sum())).tolist()
    res[k]['delta_fro'] = np.sqrt(np.diag(G[z].sum((0, 1)))).tolist()
    for nn, X_ in Gn.items():
        q = T
        v = np.array([cosm(X_[t][z].sum((0, 1)))[off].reshape(6, 5) for t in range(q)])
        res[k]['null_' + nn] = dict(mean=float(v.mean()), sd=float(v.std()), absmax=float(abs(v).max()))
    for mi, m in enumerate(M): res[f'{k}_{m}'] = {a: b for a, b in describe(G[z][:, mi].sum(0)).items() if a in ('mean_cos', 'min_cos', 'max_cos', 'shared_mean')} | {'rel_fro': (np.sqrt(np.diag(G[z][:, mi].sum(0))) / np.sqrt((BW[z][:, mi] ** 2).sum())).tolist()}
res['visit_weighted'] = describe((G * g3[:, None, None, None]).sum((0, 1)))
lay = [cosm(G[l].sum(0))[off].mean() for l in range(24)]; res['layer_mean_cos'] = lay
la, lb = np.where(core)[0], np.where(~core)[0]
boot = [cosm(G[rng.choice(la, 12)].sum((0, 1)))[off].mean() - cosm(G[rng.choice(lb, 12)].sum((0, 1)))[off].mean() for _ in range(4000)]
res['boot_looped_minus_other'] = np.percentile(boot, [2.5, 50, 97.5]).tolist()
ba = [cosm(G[rng.choice(24, 24)].sum((0, 1)))[off].mean() for _ in range(4000)]; res['boot_mean_cos_all'] = np.percentile(ba, [2.5, 97.5]).tolist()
json.dump(res, open(SUM, 'w'), indent=1)
