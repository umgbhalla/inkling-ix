"""How many tokens does a step keep when it checks W guesses, as a line or as a tree? Replay on recorded texts, no GPU.

usage: width.py DIR   DIR holds so_NAME.ids (prompt and the model's own greedy text), the prompt as sp_NAME.ids or NAME.ids,
                      and optionally dr_NAME.txt ("position, 7 guesses, 7 confidences" from ix draft).
Guesses come from the text so far (what followed the longest equal ending) and, where recorded, the ready-made drafter.
Chances are taken from the other texts, never from the one replayed. Whether the guesses are right is measured, step costs are estimates.
"""
import heapq, math, pathlib, sys
from collections import defaultdict

DIR, LONG, EDGES = pathlib.Path(sys.argv[1]), 12, [.2, .3, .4, .5, .6, .7, .8, .9, .95, .98]
WIDTHS = [1, 2, 4, 8, 16, 29, 32, 64, 100]
read = lambda p: [int(x) for x in p.read_text().split()]

class Text:
    def __init__(self, path):
        self.name, self.ids = path.stem[3:], read(path); prompt = DIR / f"sp_{self.name}.ids"
        self.start = len(read(prompt if prompt.exists() else DIR / f"{self.name}.ids")); self.draft = {}
        d = DIR / f"dr_{self.name}.txt"
        for line in (d.read_text().splitlines() if d.exists() else []):
            v = line.split()
            if len(v) == 15: self.draft[int(v[0])] = [(int(a), sum(float(c) >= e for e in EDGES)) for a, c in zip(v[1:8], v[8:])]
        self.after = defaultdict(lambda: defaultdict(int))      # ending -> next token -> last place seen; places keep the past clean
        self.seen = defaultdict(list)
        for i in range(1, len(self.ids)):
            for n in range(1, min(LONG, i) + 1): self.seen[tuple(self.ids[i - n:i])].append(i)

    def follow(self, ending, now):
        """Next tokens seen after the longest equal endings before position now: (token, class), best first."""
        out, used = [], set()
        for n in range(min(LONG, len(ending)), 0, -1):
            count = defaultdict(int)
            for i in self.seen.get(tuple(ending[-n:]), ()):
                if i < now: count[self.ids[i]] += 1
            for tok, c in sorted(count.items(), key=lambda t: -t[1]):
                if tok not in used: used.add(tok); out.append((tok, ("text", n, min(len(used), 4), min(c, 3))))
        return out[:8]

    def children(self, path, now, line, source):
        """Candidates after path. line: how many recorded guesses path has followed, or -1."""
        got = {}
        if "drafter" in source and 0 <= line < 7 and now - 1 in self.draft:
            tok, c = self.draft[now - 1][line]; got[tok] = (("draft", c), line + 1)
        for tok, c in self.follow(self.ids[max(0, now - LONG):now] + path, now):
            if tok not in got: got[tok] = (c, -1)
        return got

def learn(texts, source):
    hit, seen = defaultdict(float), defaultdict(float)
    for t in texts:
        for now in range(t.start, len(t.ids)):
            path, line = [], 0
            for k in range(8):                                  # along the true path, as a tree would meet it
                if now + k >= len(t.ids): break
                true, nxt = t.ids[now + k], -1
                for tok, (c, l) in t.children(path, now, line, source).items():
                    seen[c] += 1; hit[c] += tok == true
                    if tok == true: nxt = l
                path.append(true); line = nxt
    return lambda c: (hit[c] + .1) / (seen[c] + 1)

def kept(t, now, width, chance, source, tree, floor=0.0):
    """Tokens a step gives: right guesses in a row plus the model's own next one. Also the number of tokens in the step."""
    heap, n, used, best = [(-1.0, 0, [], 0, True)], 0, 1, 0
    while heap and used <= width:
        p, _, path, line, true = heapq.heappop(heap)
        if path:
            if used == width or -p < floor: break
            used += 1
            if true: best = max(best, len(path))
        kids = sorted(((chance(c), tok, l) for tok, (c, l) in t.children(path, now, line, source).items()), reverse=True)
        for q, tok, l in kids if tree else kids[:1]:
            i = now + len(path); n += 1
            heapq.heappush(heap, (p * q, n, path + [tok], l, true and i < len(t.ids) and t.ids[i] == tok))
    return best + 1, used

NOW = [15.1, 20.9, 25.3, 29.0, 32.3, 36.4, 39.2, 42.0]
def today(n): return NOW[n - 1] if n <= 8 else 42.0 + (n - 8) * (341 - 42) / 248       # [M] 1..8 and 256 tokens, straight line between [E]
def ideal(n):                                                                          # floor of lean/spec/IxSpec/Engine.lean, random experts [E]
    e = 128 * (1 - (1 - 8 / 128) ** n); return max(5.78 + e * 0.4473 + (1.81 if n > 1 else 0.62), 0.567 * n)

def run(texts, chance, source, tree, width, cost, floor=None):
    tokens = ms = steps = 0; per = {}
    for t in texts:
        now, a, b = t.start, 0, 0.0
        while now < len(t.ids):
            k, used = kept(t, now, width, chance[t.name], source, tree, floor or 0.0)
            now += k; a += k; b += cost(used) + (3.3 if "drafter" in source and t.draft else 0); steps += 1
        per[t.name] = 1000 * a / b; tokens += a; ms += b
    return tokens / steps, len(per) / sum(1 / v for v in per.values()), per

if __name__ == "__main__":
    texts = [Text(p) for p in sorted(DIR.glob("so_*.ids"))]; print(len(texts), "texts,", sum(len(t.ids) - t.start for t in texts), "written tokens")
    drafted = [t for t in texts if t.draft]
    for source, group in (("text", texts), ("text+drafter", drafted)):
        chance = {t.name: learn([o for o in group if o is not t], source) for t in group}
        print(f"\n{source}, {len(group)} texts\nwidth  kept per step: line, tree   tok/s with today's steps, at the memory floor (tree)")
        for w in WIDTHS:
            line = run(group, chance, source, False, w, today)[0]; tr = run(group, chance, source, True, w, today)
            print(f"{w:5} {line:12.2f} {tr[0]:7.2f} {tr[1]:14.1f} {run(group, chance, source, True, w, ideal)[1]:10.1f}")
        for label, cost in (("today", today), ("floor", ideal)):
            best = max((run(group, chance, source, True, 100, cost, f) + (f,) for f in (.02, .05, .1, .15, .2, .3, .4, .5, .6)), key=lambda r: r[1])
            v = sorted(best[2].items(), key=lambda x: x[1])
            print(f"width by chance, {label}: guess while chance >= {best[3]}: kept {best[0]:.2f}, {best[1]:.1f} tok/s; worst {v[0][0]} {v[0][1]:.0f}, best {v[-1][0]} {v[-1][1]:.0f}")
