"""Replay recorded siblings on their true parent, never after a divergence."""
import json
from pathlib import Path
import sys

from ceiling import ROOT, COPY_US, bound


def load(path):
    lines = path.read_text().splitlines()
    fields = dict(pair.split('=', 1) for pair in lines[0].split()[1:])
    case = fields['name']
    data = json.loads((ROOT.parent/'inkling-ix-perf/categories-20261223/raw'/f'{case}.json').read_bytes())
    target = list(map(int, data['ids'].split()))
    start = data['prompt_tokens']
    rows = []
    for line in lines[1:]:
        if line.startswith('[M]'):
            break
        v = line.split()
        i = len(rows)
        assert len(v) == 57 and int(v[0]) == start+i
        scores = []
        ranks = []
        for j in range(7):
            k = 1+8*j
            ids = list(map(int, v[k:k+4]))
            probs = list(map(float, v[k+4:k+8]))
            assert len(set(ids)) == 4 and all(0 <= p <= 1 for p in probs)
            truth = target[i+1+j]
            ranks.append(1+ids.index(truth) if truth in ids else 0)
            scores.append(probs)
        hits = next((j for j, r in enumerate(ranks) if r != 1), 7)
        rows.append((hits,ranks,scores))
    assert rows and len(rows) == int(fields['anchors']) and lines[-1].startswith('[M] gpu_s=')
    return case, rows


def replay(rows, policy, slope=2250):
    # For the oracle, choose whether to add a single correct leaf at a
    # known miss. The deployable comparison uses no target information.
    costs = [0.]*(len(rows)+1)
    decisions = {}
    for i in reversed(range(len(rows))):
        hits,ranks,scores = rows[i]
        if len(rows)-i < 8:
            costs[i] = bound.COST[0]+costs[i+1]
            decisions[i] = (i+1, None, False)
            continue
        k = bound.choose([p[0] for p in scores])
        j = i + min(hits,k)+1
        miss = ranks[hits] if hits < k else None
        choices = [(0, False)]
        if policy == 'oracle' and miss:
            choices.append((miss-1,True))
        if policy == 'confidence' and k:
            # Choose the most probable divergent child by cumulative
            # prefix probability. Charge it even if the main line wins.
            p = 1.
            chances = []
            for slot in range(k):
                chances.append(p*scores[slot][1])
                p *= scores[slot][0]
            best = max(range(k), key=chances.__getitem__)
            if chances[best] >= 0.20:
                choices = [(1, best == hits and miss == 2)]
        def price(extra,won):
            width = k + extra
            return (bound.DRAFT + bound.COST[min(7,width)] + max(0,width-7)*slope
                    + extra*COPY_US + costs[j+int(won)])
        extra,won = min(choices, key=lambda x: price(*x))
        costs[i] = price(extra,won)
        decisions[i] = (j+int(won),miss,extra>0)
    i = forks = 0
    misses = []
    while i < len(rows):
        i,miss,branch = decisions[i]
        forks += branch
        if miss is not None:
            misses.append(miss)
    return costs[0], forks, misses


if __name__ == '__main__':
    data = dict(load(Path(p)) for p in sys.argv[1:])
    assert data and len(data) == len(sys.argv)-1
    for name, rows in data.items():
        wrong = [r[h] for h,r,_ in rows if h<7]
        _,_,reached = replay(rows,'line')
        counts = lambda v: [v.count(k) for k in [2,3,4,0]]
        print(name, '[M] anchors', len(rows), 'first miss by rank 2/3/4/absent', counts(wrong),
              '[E] at line cursors', counts(reached))
    for slope in (2250,3600):
        base = sum(replay(rows,'line',slope)[0] for rows in data.values())
        for policy in ('confidence','oracle'):
            results = [replay(rows,policy,slope) for rows in data.values()]
            total = sum(v[0] for v in results)
            print(f'[E] {policy} slope_us={slope} gain={100*(base/total-1):+.2f}% forks={sum(v[1] for v in results)}')
