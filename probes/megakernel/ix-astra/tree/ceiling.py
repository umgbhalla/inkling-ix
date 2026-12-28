"""Counterfactual bounds on recorded Instruct hits. No GPU or model required."""

from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'probes/narrow'))
import bound

HITS = ROOT.parent / 'inkling-ix-perf/drafters/narrow/model/hits.json'
# Private branch delta per visit. Attention K/V are BF16. Conv K/V and
# projection/MLP inputs are float. Charge read + write at nominal bandwidth.
KV = 48 * 2 * 1024 * 2
CONV = 48 * (2 * 1024 + 2 * 2304) * 4
COPY_US = 2 * (KV + CONV) / 510_000


def oracle(trace, rank, slope, optional=False, cache=COPY_US):
    """One sibling leaf at the exact first miss. Re-evaluate every shifted cursor."""
    n = len(trace)
    costs = [0.0] * (n + 1)
    forks = [0] * (n + 1)
    for i in reversed(range(n)):
        hits, conf = trace[i]
        eligible = n - i >= 8
        k = bound.choose(conf) if eligible else 0
        j = i + min(hits, k) + 1
        draft = bound.DRAFT if eligible else 0
        costs[i] = draft + bound.COST[k] + costs[j]
        forks[i] = forks[j]
        if hits >= k:
            continue
        # Keep the entire main line. A correct sibling allows one further
        # target output. Do not reuse logits beyond the divergent parent.
        extra = rank - 1
        wide = k + extra
        price = bound.COST[min(7, wide)] + slope * max(0, wide - 7)
        candidate = draft + price + extra * cache + costs[j + 1]
        if not optional or candidate < costs[i]:
            costs[i] = candidate
            forks[i] = 1 + forks[j + 1]
    return costs[0], forks[0]


def main():
    traces = json.loads(HITS.read_bytes())['traces']
    base = {}
    histogram = Counter()
    nonempty = calls = 0
    for name, trace in traces.items():
        time, total, _, path = bound.schedule(trace, 'confidence')
        base[name] = time
        misses = Counter(trace[i][0] + 1 for i, k, a, _ in path if a <= k)
        histogram.update(misses)
        nonempty += sum(k > 0 for _, k, _, _ in path)
        calls += total
        print('[E] line', name, 'calls', total, 'first_miss_slots', sorted(misses.items()))
    print('[M] positions', sum(map(len, traces.values())), '[E] rounds', calls,
          'nonempty', nonempty, 'misses', sum(histogram.values()), sorted(histogram.items()))
    print('[S] KV', KV, 'conv', CONV, '[E] us per extra node', COPY_US)
    for optional in (False, True):
        for slope in (2250, 3600):
            for rank in (2, 3, 4):
                runs = {name: oracle(trace, rank, slope, optional) for name, trace in traces.items()}
                pooled = sum(base.values()) / sum(v[0] for v in runs.values())
                code = base['code'] / runs['code'][0]
                print(f'[E] optional={optional} slope_us={slope} rank={rank} '
                      f'pooled={100*(pooled-1):+.2f}% code={100*(code-1):+.2f}% '
                      f'forks={sum(v[1] for v in runs.values())}')


if __name__ == '__main__':
    main()
