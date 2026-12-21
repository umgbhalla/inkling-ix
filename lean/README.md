# lean/

- spec/ — IxSpec: Lean v4.37.0 + Mathlib b19a33db. Build: `cd spec && lake exe cache get && lake build` (never build Mathlib from source; run with `taskpolicy -b`).
- Axiom check: `lake env lean scripts/axioms.lean` must list only propext, Classical.choice, Quot.sound.

| Theorem | File | spec/04 id |
|---|---|---|
| slot_lt, slot_injective, slot_surjective | IxSpec/Slots.lean | S1 |
| ring_distinct, ring_tight, window_safe | IxSpec/Ring.lean | S2 |
| sink_denominator | IxSpec/Softmax.lean | A4 |
| shift_invariant | IxSpec/Softmax.lean | A3 |
