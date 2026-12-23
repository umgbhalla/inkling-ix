# jsondiff.py

Works on JSON values: dict, list, str, int, float, bool, None. No function changes its inputs, and results share no mutable parts with the inputs.

- `diff(a, b)` returns a list of operations that turns a into b. Equal values give an empty list. true and 1 are different values, 1 and 1.0 are equal.
- `apply(a, ops)` returns the changed value.
- `invert(ops)` returns operations that undo them: `apply(apply(a, ops), invert(ops)) == a`.

An operation is a dict with `op` and `path` (a list of keys and list indexes):
- `{"op": "add", "path": p, "value": v}` adds a key, or inserts into a list before that index
- `{"op": "remove", "path": p, "old": v}`
- `{"op": "replace", "path": p, "old": v, "value": w}`, with path [] for the whole value

Operations are applied in order. Dicts are compared key by key, so a change deep inside gives an operation with a deep path, not a replaced parent.
Lists: inserting or removing one element in a list must give exactly one operation, wherever it is.
`apply` raises ValueError when `old` does not match, a path does not exist, or `add` hits an existing key.
