# murf / ink.py: look at Inkling-2-Mini from the safetensors file without loading it.
# Tensors are memory-mapped one at a time; free() drops them.
import json, struct, re, gc, numpy as np, matplotlib.pyplot as plt
from IPython.display import Markdown, display

import os
MODEL = os.environ.get('IX_MODEL', os.path.expanduser('~/models/Inkling-2-Mini-Instruct'))
FILE = MODEL + '/model-00001-of-00001.safetensors'
with open(FILE, 'rb') as f:
    n = struct.unpack('<Q', f.read(8))[0]
    HDR = json.loads(f.read(n))
HDR.pop('__metadata__', None)
BASE = 8 + n
CFG = json.load(open(MODEL + '/config.json'))['text_config']
GLOBAL = [5, 11, 17, 23]
_cache = {}

def _e4m3_table():
    t = np.zeros(256, np.float32)
    for b in range(256):
        s, e, m = b >> 7, (b >> 3) & 15, b & 7
        v = (m / 8) * 2.0 ** -6 if e == 0 else (1 + m / 8) * 2.0 ** (e - 7)
        t[b] = np.nan if (e == 15 and m == 7) else (-v if s else v)
    return t
E4M3 = _e4m3_table()

def T(name):
    """One tensor as float32 (bf16, f32, f8 decoded); U8 stays raw bytes."""
    if name in _cache: return _cache[name]
    h = HDR[name]; a, b = h['data_offsets']; shape = h['shape']
    raw = np.memmap(FILE, np.uint8, 'r', BASE + a, (b - a,))
    d = h['dtype']
    if d == 'BF16': x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(shape)
    elif d == 'F32': x = np.array(raw.view(np.float32)).reshape(shape)
    elif d == 'F8_E4M3': x = E4M3[raw].reshape(shape)
    else: x = raw.reshape(shape)
    _cache[name] = x
    return x

def free():
    _cache.clear(); gc.collect(); print('released all tensors')

def nbytes(h): return h['data_offsets'][1] - h['data_offsets'][0]
def gb(b): return f'{b/1e9:.3f} GB'

def summary():
    tot = sum(nbytes(h) for h in HDR.values())
    txt = sum(nbytes(h) for k, h in HDR.items() if k.startswith('model.llm.'))
    vis = sum(nbytes(h) for k, h in HDR.items() if k.startswith('model.visual.'))
    c = CFG
    display(Markdown(f"""## Inkling-2-Mini (Instruct)
| item | value |
|---|---|
| file | {gb(tot)} total, text {gb(txt)}, vision {gb(vis)} |
| hidden | {c['hidden_size']} |
| layers | {c['num_hidden_layers']} physical; layers 6..17 run 3 times, giving **48 visits** |
| attention | {c['num_attention_heads']} q heads, {c['num_key_value_heads']} kv heads, head dim {c['head_dim']}, **no RoPE**: relative bias (d_rel {c['d_rel']}, extent {c['rel_extent']}) |
| global layers | {GLOBAL} (full history); all others slide over {c['sliding_window_size']} tokens |
| short conv | kernel {c['sconv_kernel_size']} on k, v, and the attn and mlp inputs |
| MoE | {c['n_routed_experts']} experts, top {c['num_experts_per_tok']}, intermediate {c['intermediate_size']}, route scale {c['route_scale']}, softcaps gate {c['mlp_gate_softcap']} / up {c['mlp_up_softcap']} |
| expert formats | NVFP4 in layers 0-19, MXFP8 in 20-23 |
| residual | depth-wise attention over blocks of {c['n_layers_per_attn_res_block']} layers |
| loop | core {c['loop_config']['core_start']}..{c['loop_config']['core_end']-1}, {c['loop_config']['num_passes']} passes, controllers of rank {c['loop_config']['gate_rank']} |
| vocab | {c['vocab_size']} padded, {c['unpadded_vocab_size']} real; final softcap {c['final_logit_softcapping']} |
"""))

def schedule():
    phase = [('prelude', l, 0) for l in range(6)] + [(f'pass {p}', l, p) for p in range(3) for l in range(6, 18)] + [('coda', l, 0) for l in range(18, 24)]
    colors = {'prelude': '#4C78A8', 'pass 0': '#F58518', 'pass 1': '#E45756', 'pass 2': '#B279A2', 'coda': '#54A24B'}
    fig, ax = plt.subplots(figsize=(14, 2.6))
    for v, (ph, l, p) in enumerate(phase):
        g = l in GLOBAL
        ax.bar(v + 1, 1, color=colors[ph], edgecolor='black' if g else 'white', linewidth=2 if g else 0.5, hatch='//' if g else None)
        ax.text(v + 1, 0.5, str(l), ha='center', va='center', fontsize=8, color='white')
    for v in (6.5, 18.5, 30.5, 42.5): ax.axvline(v, color='black', lw=1)
    ax.set_xlim(0.5, 48.5); ax.set_yticks([]); ax.set_xlabel('visit (1..48); number = physical layer; hatched = global attention')
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in colors.values()], labels=list(colors), ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.35), frameon=False)
    ax.set_title('One token: 48 layer visits', pad=28); plt.tight_layout(); plt.show()

def _bucket(k):
    if '.mlp.experts.' in k: return 'experts'
    if '.mlp.gate.' in k: return 'router'
    if '.controllers.' in k: return 'controllers'
    if '.attn.' in k or 'sconv' in k or 'norm' in k: return 'attention+norms'
    return 'other'

def sizes():
    B = ['experts', 'attention+norms', 'controllers', 'router']
    m = np.zeros((24, len(B)))
    for k, h in HDR.items():
        r = re.match(r'model\.llm\.layers\.(\d+)\.', k)
        if r: m[int(r.group(1)), B.index(_bucket(k))] += nbytes(h)
    fig, ax = plt.subplots(figsize=(14, 4)); bottom = np.zeros(24)
    for i, b in enumerate(B):
        ax.bar(range(24), m[:, i] / 1e6, bottom=bottom, label=b); bottom += m[:, i] / 1e6
    ax.set_xticks(range(24)); ax.set_xlabel('physical layer'); ax.set_ylabel('MB stored'); ax.legend()
    for l in GLOBAL: ax.get_xticklabels()[l].set_color('red')
    ax.set_title('Bytes stored per layer (red = global). Experts dominate; MXFP8 layers 20-23 are about 2x the NVFP4 ones'); plt.tight_layout(); plt.show()
    rest = {k: nbytes(h) for k, h in HDR.items() if k.startswith('model.llm.') and not k.startswith('model.llm.layers.')}
    big = sorted(rest.items(), key=lambda x: -x[1])[:6]
    display(Markdown('| outside the layers | bytes |\n|---|---|\n' + '\n'.join(f'| {k} | {gb(v)} |' for k, v in big)))

def layer(l):
    pre = f'model.llm.layers.{l}.'
    rows = sorted((k[len(pre):], h['dtype'], h['shape'], nbytes(h)) for k, h in HDR.items() if k.startswith(pre))
    kind = 'global' if l in GLOBAL else 'local (window 1024)'
    loop = 'core, 3 passes' if 6 <= l < 18 else ('prelude' if l < 6 else 'coda')
    fmt = 'NVFP4' if l < 20 else 'MXFP8'
    display(Markdown(f'## Layer {l}: {kind}, {loop}, experts {fmt}\n| tensor | dtype | shape | MB |\n|---|---|---|---|\n' +
        '\n'.join(f'| {n} | {d} | {s} | {b/1e6:.2f} |' for n, d, s, b in rows) + f'\n\n**total {sum(r[3] for r in rows)/1e6:.1f} MB**'))
    fig, ax = plt.subplots(2, 2, figsize=(14, 7))
    for nm in ('attn_norm', 'q_input_norm', 'k_input_norm', 'v_input_norm', 'mlp_norm'):
        if pre + nm + '.weight' in HDR: ax[0, 0].plot(T(pre + nm + '.weight'), lw=0.6, label=nm)
    ax[0, 0].set_title('RMSNorm gains over the 2304 channels'); ax[0, 0].legend(fontsize=7)
    b = T(pre + 'mlp.gate.bias'); ax[0, 1].bar(range(128), b, color=np.where(b > 0, '#E45756', '#4C78A8'))
    ax[0, 1].set_title('router bias per expert (added before top-8 choice)')
    s = T(pre + 'attn.attn_sink_proj.weight'); ax[1, 0].bar(range(24), np.linalg.norm(s, axis=1))
    ax[1, 0].set_title('learned sink: projection norm per q head')
    q = T(pre + 'attn.q_l2_clip.scale'); im = ax[1, 1].imshow(q, aspect='auto', cmap='magma'); fig.colorbar(im, ax=ax[1, 1])
    ax[1, 1].set_title('q L2-clip scale: 24 heads x 128 dims'); plt.tight_layout(); plt.show()

def router():
    b = np.stack([T(f'model.llm.layers.{l}.mlp.gate.bias') for l in range(24)])
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    im = ax[0].imshow(b, aspect='auto', cmap='coolwarm', vmin=-np.abs(b).max(), vmax=np.abs(b).max()); fig.colorbar(im, ax=ax[0])
    ax[0].set_title('router bias: layer x expert'); ax[0].set_xlabel('expert'); ax[0].set_ylabel('layer')
    a = np.stack([T(f'model.llm.layers.{l}.mlp.experts.w13_weight_amax') for l in range(20)])
    im = ax[1].imshow(a, aspect='auto', cmap='viridis'); fig.colorbar(im, ax=ax[1])
    ax[1].set_title('NVFP4 w13 amax per expert (largest weight), layers 0-19'); ax[1].set_xlabel('expert')
    plt.tight_layout(); plt.show()

def attnres():
    names, vecs = [], []
    for l in range(24):
        key = f'model.llm.attn_res.attn_queries.{l}'
        if key in HDR:
            q = T(key)
            for i, row in enumerate(np.atleast_2d(q)): names.append(f'a{l+1}' + ('qkv'[i] if q.ndim == 2 else '')); vecs.append(row)
        names.append(f'm{l}'); vecs.append(T(f'model.llm.attn_res.mlp_queries.{l}'))
    names.append('out'); vecs.append(T('model.llm.attn_res.output_query'))
    V = np.stack(vecs); U = V / np.linalg.norm(V, axis=1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={'width_ratios': [3, 1]})
    im = ax[0].imshow(U @ U.T, cmap='coolwarm', vmin=-1, vmax=1); fig.colorbar(im, ax=ax[0])
    ax[0].set_title('cosine similarity of the depth-mixing queries (a = attention input of layer, m = mlp input)')
    step = max(1, len(names) // 25); ax[0].set_xticks(range(0, len(names), step)); ax[0].set_xticklabels(names[::step], rotation=90, fontsize=7)
    ax[0].set_yticks(range(0, len(names), step)); ax[0].set_yticklabels(names[::step], fontsize=7)
    ax[1].barh(range(len(names)), np.linalg.norm(V, axis=1)); ax[1].invert_yaxis(); ax[1].set_title('query norm'); ax[1].set_yticks([])
    plt.tight_layout(); plt.show()

def hidden():
    display(Markdown("""## Hidden state: not one residual stream
- **Blocks:** the state is a list of stored blocks plus a running partial P, all bf16 [tokens, 2304]. At layers 0, 6, 12 and 18, P is pushed as a new block and restarts.
- **Depth attention (attn_res):** each layer input is a softmax over the stored blocks plus P, using one learned query vector (local layers) or three (global layers: separate q, k, v inputs). Logits use RMS-normalized sources. So every layer input is an exact weighted sum of x0, B1, B2, B3 and P.
- **Final state:** blocks [x0, B1, B2 (pass 2), B3 (pass 2)] and P = B4. The output head mixes them with the output query, then norm, unembed and 30 tanh(s/30).
- **Loop:** layers 6..17 run 3 passes. Each pass restarts from the prelude state (x0, B1). Later passes see earlier passes only through **messages**: a 2-source depth attention over the previous pass's B2 and B3, with the cross-pass query tensors.
- **Controllers (rank 64):** per stream (attn, k, v, mlp) in passes 1-2: n = [norm(d); norm(m)], h = down n, out = (1 - tanh(forget h)) d + tanh(gain h) m. A learned keep and gain decide how much of the earlier pass enters.
- **State that persists per token:** KV for 48 visits (8 global visits keep everything, 32 KiB per token; 40 local visits keep 1024 tokens) plus conv state (last 3 inputs of 4 streams per visit, about 1.8 MiB per sequence). Messages are recomputed, never stored.
"""))
print('ink loaded: summary() schedule() sizes() layer(l) router() attnres() hidden() free()   T(name) reads one tensor')
