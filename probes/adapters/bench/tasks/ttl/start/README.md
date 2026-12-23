# Cache

`Cache(size, ttl, clock=time.monotonic)` keeps at most `size` entries.

- `put(key, value, ttl=None)` stores a value. `ttl` overrides the default for this entry. Putting an existing key replaces value and expiry and makes it the most recently used.
- `get(key, default=None)` returns the value and makes the entry the most recently used. An entry is expired when its age is equal to or greater than its ttl. Expired entries are never returned.
- When a new key does not fit, expired entries are dropped first. Only if there are none, the least recently used entry is dropped.
- `len(cache)` counts only entries that are not expired. It must not change the order of use.
- `key in cache` is false for expired entries and does not change the order of use.
- `stats()` returns a dict with `hits`, `misses` and `evicted`. `evicted` counts only entries dropped by the least recently used rule, not expired ones.
- `size` below 1 raises ValueError.
