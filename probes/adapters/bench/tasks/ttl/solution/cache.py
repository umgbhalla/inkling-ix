import time
class Cache:
    def __init__(self, size, ttl, clock=time.monotonic):
        if size < 1: raise ValueError("size")
        self.size, self.ttl, self.clock, self.d = size, ttl, clock, {}
        self.s = dict(hits=0, misses=0, evicted=0)
    def live(self, k): return k in self.d and self.clock() < self.d[k][1]
    def put(self, k, v, ttl=None):
        self.d.pop(k, None)
        if len(self.d) >= self.size:
            self.d = {x: y for x, y in self.d.items() if self.live(x)}
        if len(self.d) >= self.size:
            self.d.pop(next(iter(self.d))); self.s["evicted"] += 1
        self.d[k] = (v, self.clock() + (self.ttl if ttl is None else ttl))
    def get(self, k, default=None):
        if not self.live(k):
            self.d.pop(k, None); self.s["misses"] += 1; return default
        self.s["hits"] += 1; self.d[k] = self.d.pop(k); return self.d[k][0]
    def __len__(self): return sum(self.live(k) for k in self.d)
    def __contains__(self, k): return self.live(k)
    def stats(self): return dict(self.s)
