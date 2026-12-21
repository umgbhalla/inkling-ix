import Mathlib
/-!
# The engine's 4-bit rounding is the right one

`pick` copies the branches of `scaled_e2m1` in engine/kernels/moe.metal (sign handled apart).
It rounds a / s to E2M1 without dividing, by comparing a with midpoints times s.

These theorems are over ℝ. They carry over to the f32 kernel because each comparison there is
exact: s is an E4M3 value (at most 4 significant bits) and the midpoints have at most 3, so the
products fit in f32. That last step is checked by engine/tests/e2m1.swift, not proved here.
-/
namespace IxSpec.QuantE2M1

/-- The E2M1 magnitudes, in code order. -/
noncomputable def levels : List ℝ := [0, 1/2, 1, 3/2, 2, 3, 4, 6]

/-- Magnitudes whose code has a zero last bit. -/
def evens : List ℝ := [0, 1, 2, 4]

noncomputable def pick (a s : ℝ) : ℝ :=
  if a < 7/4 * s then
    if a < 3/4 * s then (if 1/4 * s < a then 1/2 else 0) else (if 5/4 * s < a then 3/2 else 1)
  else
    if a < 7/2 * s then (if 5/2 * s < a then 3 else 2) else (if 5 * s < a then 6 else 4)

theorem pick_mem (a s : ℝ) : pick a s ∈ levels := by
  unfold pick levels
  split_ifs <;> simp

/-- No E2M1 value is closer. Above 6 s this is saturation. -/
theorem pick_nearest (a s : ℝ) (hs : 0 < s) (ha : 0 ≤ a) :
    ∀ l ∈ levels, |a - pick a s * s| ≤ |a - l * s| := by
  intro l hl
  simp only [levels, List.mem_cons, List.not_mem_nil, or_false] at hl
  unfold pick
  split_ifs <;> rcases hl with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    rw [abs_le] <;> constructor <;>
    first
      | linarith [le_abs_self (a - 0 * s), neg_abs_le (a - 0 * s)]
      | (rcases abs_cases (a - _ * s) with ⟨h, _⟩ | ⟨h, _⟩ <;> rw [h] <;> linarith)

/-- On a tie the even code wins, as round-to-nearest-even requires. -/
theorem pick_tie_even (a s : ℝ) (hs : 0 < s) (_ha : 0 ≤ a) :
    ∀ l ∈ levels, l ≠ pick a s → |a - l * s| = |a - pick a s * s| → pick a s ∈ evens := by
  intro l hl hne heq
  simp only [levels, List.mem_cons, List.not_mem_nil, or_false] at hl
  rw [abs_eq_abs] at heq
  unfold pick at *
  split_ifs at * <;> first
    | (simp [evens]; done)
    | (exfalso
       rcases hl with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
         first
           | exact hne rfl
           | (rcases heq with h | h <;> linarith))

end IxSpec.QuantE2M1
