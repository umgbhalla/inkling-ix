"""H3 bank routing: cross-pass message AttnRes weights (B2 vs B3 of previous pass) and controller keep/gain,
per pass, core layer, stream (attn,k,v,mlp) and token, grouped by token class. Read-only on traces.
usage: bank_routing.py OUT.npz tag [tag ...]"""
import sys, os
sys.path.insert(0, '/Users/umang/hub/umgbhalla/inkling-ix/.claude/worktrees/walk-layer0/ref')
import numpy as np
from ixref.formats import Weights
from ixref import ops
RUNS = '/Users/umang/.claude/jobs/4e80c85d/tmp/runs'
CK = '/Users/umang/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors'
w = Weights(CK)
from tokenizers import Tokenizer
tok = Tokenizer.from_file('/Users/umang/models/Inkling-2-Mini-Instruct/tokenizer.json')
GLOBAL = {5, 11, 17, 23}
STREAMS = ['attn', 'k', 'v', 'mlp']
Qc = w('model.llm.middle_cycle_cross_pass_queries'); Kc = w('model.llm.middle_cycle_cross_pass_kv_queries')
CODE = set('()[]{}=<>+-*/_#@\\|&%^~$')
PUNCT = set('.,;:!?\'"')

def tclass(s, tid, pos):
    if pos == 0 and s.startswith('<|'): return 'bos'
    if s.startswith('<|') and s.endswith('|>'): return 'special'
    st = s.strip()
    if st == '': return 'space'
    if any(c.isdigit() for c in st) and all(c.isdigit() or c in '.,-' for c in st): return 'digit'
    if all(c.isalpha() or c == "'" for c in st): return 'word'
    if all(c in PUNCT for c in st): return 'punct'
    if all((not c.isalnum()) for c in st): return 'code'
    return 'mixed'

def wB2(bank, q):
    """2-source AttnRes softmax weight on bank[0] (B2), exactly as ops.attn_res (A2-A5)."""
    x = np.stack(bank); r = ops.rstd(x)
    l = (x @ (q / np.sqrt(np.float32(q.size))))[..., None] * r  # [2,T,1]
    l = l[..., 0]
    e = np.exp(l - l.max(0))
    return (e[0] / e.sum(0)), (l[0] - l[1])

def ctrl(prefix, d, m):
    n = np.concatenate([ops.bf(d * ops.rstd(d)), ops.bf(m * ops.rstd(m))], -1)
    h = ops.linear(n, w(prefix + 'down_weight'))
    gain = np.tanh(h @ w(prefix + 'gain_weight').T)
    forget = np.tanh(h @ w(prefix + 'forget_weight').T)
    return (1 - forget) * d + gain * m, 1 - forget, gain

out = {}
for tag in sys.argv[2:]:
    Z = np.load(f'{RUNS}/{tag}.npz')
    g = lambda v, k: Z['%02d.%s' % (v, k)]
    toks = [int(t) for t in Z['tokens']]; T = len(toks)
    strs = [tok.decode([t], skip_special_tokens=False) for t in toks]
    cls = [tclass(s, t, i) for i, (s, t) in enumerate(zip(strs, toks))]
    x0 = g(0, 'partial_in'); B1 = g(5, 'partial_out')
    B2 = [g(11 + 12 * p, 'partial_out') for p in range(3)]
    B3 = [g(17 + 12 * p, 'partial_out') for p in range(3)]
    W_ = np.zeros((2, 12, 4, T)); LD = np.zeros_like(W_)
    KEEP = np.zeros((2, 12, 4, T)); GAIN = np.zeros_like(KEEP); RAT = np.zeros_like(KEEP); CM = np.zeros_like(KEEP)
    GM = np.zeros((2, 12, 4, T)); MASS = np.zeros_like(KEEP)
    err = []
    for p in (1, 2):
        bank = [B2[p - 1], B3[p - 1]]
        for j in range(12):
            l = 6 + j; v = 6 + 12 * p + j
            assert int(Z['%02d.layer' % v]) == l
            P = g(v, 'partial_in')
            blocks = [x0] if l == 6 else ([x0, B1] if l <= 12 else [x0, B1, B2[p]])
            s = ops.attn_res(blocks + [P], w(f'model.llm.attn_res.attn_queries.{l - 1}'))
            s = s if len(s) == 3 else s * 3
            qs = [Qc[2 * j], Kc[2 * j], Kc[2 * j + 1], Qc[2 * j + 1]]
            for si, nm in enumerate(STREAMS):
                wb, ld = wB2(bank, qs[si]); W_[p - 1, j, si] = wb; LD[p - 1, j, si] = ld
                # share of the logit difference carried by the shared massive dims 2027/2230/378 (+B1's 1943)
                x = np.stack(bank); r = ops.rstd(x)[..., 0]; qq = qs[si] / np.sqrt(2304.)
                md = [2027, 2230, 378, 1943]
                part = (x[0][:, md] @ qq[md]) * r[0] - (x[1][:, md] @ qq[md]) * r[1]
                MASS[p - 1, j, si] = part
                m = ops.attn_res(bank, qs[si])[0]
                if nm == 'mlp':
                    A = g(v, 'A'); bnd = l % 6 == 0
                    src = blocks + ([P, A] if bnd else [P + A])
                    d = ops.attn_res(src, w(f'model.llm.attn_res.mlp_queries.{l}'))[0]
                else:
                    d = s[si]
                o, keep, gain = ctrl(f'model.llm.layers.{l}.controllers.{nm}.', d, m)
                if nm == 'mlp':
                    ref = g(v, 'moe_x'); e = np.abs(ops.rmsnorm(o, w(f'model.llm.layers.{l}.mlp_norm.weight')) - ref).max()
                else:
                    ref = g(v, 'in_' + 'qkv'[si]); e = np.abs(o - ref).max()
                err.append(float(e))
                KEEP[p - 1, j, si] = keep.mean(-1); GAIN[p - 1, j, si] = gain.mean(-1)
                GM[p - 1, j, si] = np.abs(gain).mean(-1)
                RAT[p - 1, j, si] = np.linalg.norm(gain * m, axis=-1) / np.linalg.norm(keep * d, axis=-1)
                c = (o * d).sum(-1) / np.linalg.norm(o, axis=-1) / np.linalg.norm(d, axis=-1); CM[p - 1, j, si] = c
    print(tag, 'T', T, 'ctrl recompute max|diff| (in_q/k/v exact, mlp after rmsnorm vs moe_x):', max(err), 'n', len(err))
    print(tag, 'classes', {c: cls.count(c) for c in sorted(set(cls))})
    out[tag] = dict(W=W_, LD=LD, KEEP=KEEP, GAIN=GAIN, GM=GM, RAT=RAT, CM=CM, MASS=MASS, cls=np.array(cls), strs=np.array(strs), toks=np.array(toks), err=np.array(err))
np.savez(sys.argv[1], **{f'{t}|{k}': v for t, d in out.items() for k, v in d.items()})
print('saved', sys.argv[1])
