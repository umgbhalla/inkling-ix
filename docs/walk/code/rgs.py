# rel, gate, sink on layer 0 of "The cat sat on the mat." (needs next4, next6, next7 run first)
TH_QK, TH_REL = 16 * np.sqrt(2), 8.0
def _clip(x, th):
    n = np.linalg.norm(x, axis=-1, keepdims=True); return x * np.minimum(1, th / (n + 1e-6))
def _sig(x): return 1 / (1 + np.exp(-x))

def _attn_parts():
    P = 'model.llm.layers.0.attn.'; pr = S['proj']; n = len(S['pieces'])
    q = _clip(pr['q'] * T(P + 'q_l2_clip.scale'), TH_QK)
    k = _clip(S['kc'].reshape(n, 8, 128), TH_QK)
    v = S['vc'].reshape(n, 8, 128); v = v / np.sqrt((v ** 2).mean(-1, keepdims=True) + 1e-6)
    r = _clip(pr['rel'] * T(P + 'rel_l2_clip.scale'), TH_REL)
    bias = r @ T(P + 'rel_logits_proj.proj')            # [n, 24, 1024]: one bias per distance
    return q, k, v, bias, pr['gate'], pr['sink'][..., 0]

def _scores(t, h, q, k, bias, with_bias=True):
    js = np.arange(t + 1)
    s = np.array([q[t, h] @ k[j, h // 3] / np.sqrt(128) for j in js])
    return s + (bias[t, h, t - js] if with_bias else 0), js

def rel(t=5):
    q, k, v, bias, g, z = _attn_parts(); pc = S['pieces']
    eff = [np.abs(bias[t, h, :t + 1]).mean() for h in range(24)]; h = int(np.argmax(eff))
    print('REL = learned relative-position bias. This model has NO position embedding and NO RoPE.')
    print('Attention by itself cannot tell "1 token back" from "5 tokens back". This adds that.\n')
    print('How: each token makes 16 numbers per head (rel, from step 6). They are multiplied by a')
    print('learned 16 x 1024 table, giving one bias for every distance 0..1023. That bias is ADDED')
    print('to the attention score:   score(t, j) = q_t . k_j / sqrt(128)  +  bias_t[distance t-j]')
    print('So each token, per head, decides how much it prefers near or far tokens.\n')
    s0, js = _scores(t, h, q, k, bias, False); s1, _ = _scores(t, h, q, k, bias, True)
    print('Token "%s", head %d, looking back:' % (pc[t], h))
    for j in js: print('   %6s  distance %d   content %+.2f   bias %+.2f   total %+.2f' % (pc[j], t - j, s0[j], s1[j] - s0[j], s1[j]))
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    lab = ['%s\n(d=%d)' % (pc[j], t - j) for j in js]
    ax[0].bar(lab, s0, color='#9E9E9E'); ax[0].set_title('1) content score only: q . k')
    ax[1].bar(lab, s0, color='#9E9E9E', label='content'); ax[1].bar(lab, s1 - s0, bottom=s0, color='#F58518', label='+ bias'); ax[1].legend(); ax[1].set_title('2) add the distance bias')
    w0 = np.exp(s0 - s0.max()); w0 /= w0.sum(); w1 = np.exp(s1 - s1.max()); w1 /= w1.sum()
    x = np.arange(len(js)); ax[2].bar(x - 0.2, w0, 0.4, color='#9E9E9E', label='without bias'); ax[2].bar(x + 0.2, w1, 0.4, color='#F58518', label='with bias')
    ax[2].set_xticks(x); ax[2].set_xticklabels(lab); ax[2].legend(); ax[2].set_title('3) attention weights after softmax')
    plt.tight_layout(); plt.show()
    fig, ax = plt.subplots(figsize=(15, 3.5))
    for hh in range(24): ax.plot(range(64), bias[t, hh, :64], lw=0.8, color='#F58518' if hh == h else '#BDBDBD')
    ax.set_xlabel('distance in tokens'); ax.set_ylabel('bias added'); ax.set_title('bias vs distance for "%s", all 24 heads (orange = head %d). Each head shapes its own reach.' % (pc[t], h))
    plt.tight_layout(); plt.show()
    print('\nSince when: learned relative position in attention: Shaw et al. 2018; one learned bias per')
    print('distance bucket: T5 (Raffel et al. 2019); fixed linear distance bias: ALiBi (Press et al. 2021).')
    print('Inkling\'s twist: the bias curve is computed from the token itself (16 numbers), so it changes')
    print('per token. (Paper dates from memory, not re-checked.)')

def sink(t=5):
    q, k, v, bias, g, z = _attn_parts(); pc = S['pieces']
    keep = []
    for h in range(24):
        s, _ = _scores(t, h, q, k, bias); lse = np.log(np.exp(s - s.max()).sum()) + s.max(); keep.append(_sig(lse - z[t, h]))
    keep = np.array(keep)
    print('SINK = a fake extra key that means "nothing". Softmax always hands out 100% of the attention.')
    print('With no useful token to look at, a head would still be forced to pick something. The sink')
    print('gives it a place to dump attention. The dumped part contributes zeros.\n')
    print('How: the token makes one number z per head (sink, from step 6) = the score of the fake key.')
    print('   share kept for real tokens = sigmoid(lse - z),  lse = log(sum of exp(real scores))')
    print('High z: the head mostly attends to nothing, its output shrinks toward 0.\n')
    print('Token "%s", share each head keeps (1 = all real tokens, 0 = all to the sink):' % pc[t])
    print('   ' + '  '.join('%d:%.2f' % (h, x) for h, x in enumerate(keep)))
    fig, ax = plt.subplots(1, 2, figsize=(15, 4), gridspec_kw={'width_ratios': [1, 2]})
    h = int(np.argmin(keep)); s, js = _scores(t, h, q, k, bias)
    allw = np.exp(np.r_[s, z[t, h]] - max(s.max(), z[t, h])); allw /= allw.sum()
    ax[0].bar([pc[j] for j in js] + ['SINK'], allw, color=['#9E9E9E'] * len(js) + ['#E45756'])
    ax[0].set_title('head %d of "%s": softmax with the sink slot' % (h, pc[t]))
    ax[1].bar(range(24), keep, color='#4C78A8'); ax[1].bar(range(24), 1 - keep, bottom=keep, color='#E45756')
    ax[1].set_xlabel('head'); ax[1].set_title('blue = attention kept on real tokens, red = sent to the sink'); plt.tight_layout(); plt.show()
    print('\nSince when: big models were found to dump attention on the first token as a makeshift sink')
    print('(StreamingLLM, Xiao et al. 2023); "softmax off by one" (Evan Miller 2023) proposed the empty slot;')
    print('gpt-oss (2025) has a learned sink per head. Here the sink score is computed from the token, so')
    print('it changes per token. (From memory, not re-checked.)')

def gate(t=5):
    q, k, v, bias, g, z = _attn_parts(); pc = S['pieces']; h = 0
    s, js = _scores(t, h, q, k, bias); w = np.exp(s - s.max()); w /= w.sum()
    o = sum(w[j] * v[j, h // 3] for j in js); gt = _sig(g[t, h])
    print('GATE = a per-number volume knob on the attention result.')
    print('Attention mixes values of other tokens. The gate, computed from the CURRENT token, decides')
    print('how much of each of the 128 numbers of that mix to let through, per head:\n')
    print('   out = attention_result * sigmoid(gate)        sigmoid squeezes gate into 0..1\n')
    print('Why: without it, a head must always write its mix into the stream. With it, the token can')
    print('switch a head (or parts of it) off. It also adds a non-linearity right after attention.\n')
    print('Token "%s", head %d, first 8 of 128 numbers:' % (pc[t], h))
    print('   result      ' + ' '.join('%+.2f' % x for x in o[:8]))
    print('   sigmoid(g)  ' + ' '.join('%5.2f' % x for x in gt[:8]))
    print('   out         ' + ' '.join('%+.2f' % x for x in (o * gt)[:8]))
    fig, ax = plt.subplots(3, 1, figsize=(15, 7), sharex=True)
    ax[0].bar(range(128), o, color='#9E9E9E'); ax[0].set_title('1) attention result for "%s", head %d (128 numbers)' % (pc[t], h))
    ax[1].bar(range(128), gt, color='#F58518'); ax[1].set_ylim(0, 1); ax[1].set_title('2) gate: sigmoid(g), 0 = closed, 1 = open')
    ax[2].bar(range(128), o * gt, color='#54A24B'); ax[2].set_title('3) what goes on: result x gate'); plt.tight_layout(); plt.show()
    allg = _sig(g[t]); fig, ax = plt.subplots(figsize=(15, 2.8))
    ax.imshow(allg, aspect='auto', cmap='Oranges', vmin=0, vmax=1); ax.set_ylabel('head'); ax.set_xlabel('dim'); ax.set_title('all 24 heads x 128 gates for "%s" (dark = open)' % pc[t]); plt.tight_layout(); plt.show()
    print('\nSince when: sigmoid gates on attention output, studied in "Gated Attention for Large Language')
    print('Models" (Qwen team, Qiu et al. 2025), used in Qwen3-Next; gating itself goes back to LSTMs (1997)')
    print('and GLU (Dauphin et al. 2016). (From memory, not re-checked.)')

def rgs():
    rel(); sink(); gate()
