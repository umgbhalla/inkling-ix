#!/usr/bin/env python3
"""Aggregate engine Profile output for the stage-split probe.
Maps current profile stage keys with the old hyperion bucket rules (plus rowpair_/plan_rowpair),
then merges to experts, dense, attention and cache, rest. Gap = span - sum(stage times)."""
import re, sys

def old_bucket(names):
    names = names.replace(' ', ',')
    if names.startswith(('expert_', 'rowpair_')): return 'experts'
    if names.startswith(('wq_du.weight', 'wo_conv', 'windowed_wo', 'wo_ud.weight')): return 'dense'
    if any(k in names for k in ('attention_all', 'attention_chunk', 'kv_store', 'query_chunk')): return 'attention'
    if names.startswith(('head_', 'unembed.weight', 'argmax')): return 'head'
    if 'down_weight' in names or names.startswith('controller'): return 'controllers'
    if names.startswith(('gate.weight', 'route', 'plan_experts', 'plan_rowpair')): return 'routing'
    if 'norm' in names or 'attn_res' in names: return 'norms'
    if names.startswith(('quant_', 'swiglu', 'sum_experts', 'residual', 'epilogue', 'conv_static', 'embed')): return 'glue'
    raise ValueError(names)

def parse(path):
    lines = open(path).read().splitlines()
    step = [l for l in lines if l.startswith('STEP ')]
    span = None; stages = None; rows = []
    for l in lines:
        m = re.match(r'\s*([0-9.]+) ms\s+\d+ x\s+[0-9.]+ us\s+(.*)$', l)
        if m: rows.append((float(m.group(1)), m.group(2).strip()))
        m = re.match(r'\s*([0-9.]+) ms in stages, ([0-9.]+) ms first start to last end', l)
        if m: stages, span = float(m.group(1)), float(m.group(2))
    assert step and span is not None
    buckets = {}
    for ms, names in rows:
        b = old_bucket(names)
        buckets[b] = buckets.get(b, 0.0) + ms
    group = {
        'experts': buckets.get('experts', 0.0),
        'dense': buckets.get('dense', 0.0),
        'attention_cache': buckets.get('attention', 0.0),
        'rest': sum(v for k, v in buckets.items() if k not in ('experts', 'dense', 'attention')),
    }
    group['gap'] = span - stages
    print(step[0])
    print('old buckets:', ' '.join(f'{k}={v:.3f}' for k, v in sorted(buckets.items())))
    print('groups:', ' '.join(f'{k}={v:.3f}' for k, v in group.items()))
    return group, buckets

if __name__ == '__main__':
    for p in sys.argv[1:]:
        print('==', p)
        parse(p)
