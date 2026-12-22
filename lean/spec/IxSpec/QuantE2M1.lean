import Mathlib.Data.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic
/-!
# The engine's 4-bit rounding is the right one

`pick` copies the branches of `scaled_e2m1` in engine/kernels/moe.metal (sign handled apart).
It rounds a / s to E2M1 without dividing, by comparing a with midpoints times s.

The first theorems are over ℝ. `kernel_eq_pick` carries them to f32: s is an E4M3 value (at most 4 significant bits)
and the constants have at most 3, so every product in the kernel fits in f32 and is not rounded. Assumed: f32
multiplication returns the exact product when that is a normal f32 number or zero. engine/tests/e2m1.swift checks the
Metal code itself, for every scale and both neighbours of every midpoint.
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

/-! ## The same in f32 -/

/-- Normal f32 numbers and zero, at least those needed here: an integer below 2^24 times a power of two. -/
def IsF32 (x : ℝ) : Prop := ∃ (m : ℕ) (e : ℤ), m < 2 ^ 24 ∧ -126 ≤ e ∧ e ≤ 104 ∧ x = m * (2 : ℝ) ^ e

/-- Finite E4M3 magnitudes: a 4-bit integer times 2^-9 ... 2^5. -/
def IsE4M3 (s : ℝ) : Prop := ∃ (m : ℕ) (e : ℤ), m < 16 ∧ -9 ≤ e ∧ e ≤ 5 ∧ s = m * (2 : ℝ) ^ e

/-- The kernel with its rounded products. `rd` is the rounding of f32 multiplication. -/
noncomputable def kernel (rd : ℝ → ℝ) (a s : ℝ) : ℝ :=
  rd ((if a < rd (7/4 * s) then
    if a < rd (3/4 * s) then (if rd (1/4 * s) < a then 1/2 else 0) else (if rd (5/4 * s) < a then 3/2 else 1)
  else
    if a < rd (7/2 * s) then (if rd (5/2 * s) < a then 3 else 2) else (if rd (5 * s) < a then 6 else 4)) * s)

/-- Quarters up to 63/4 times an E4M3 value need no rounding. -/
theorem quarter_mul_isF32 (k : ℕ) (hk : k < 64) (s : ℝ) (hs : IsE4M3 s) : IsF32 ((k : ℝ) / 4 * s) := by
  obtain ⟨m, e, hm, h1, h2, rfl⟩ := hs
  refine ⟨k * m, e - 2, ?_, by omega, by omega, ?_⟩
  · calc k * m ≤ 64 * 16 := Nat.mul_le_mul hk.le hm.le
      _ < 2 ^ 24 := by norm_num
  · rw [zpow_sub₀ (by norm_num : (2 : ℝ) ≠ 0)]
    push_cast
    ring

/-- In f32 the kernel gives exactly `pick a s * s`. -/
theorem kernel_eq_pick (rd : ℝ → ℝ) (hrd : ∀ x, IsF32 x → rd x = x) (a s : ℝ) (hs : IsE4M3 s) :
    kernel rd a s = pick a s * s := by
  have q : ∀ (c : ℝ) (k : ℕ), k < 64 → c = (k : ℝ) / 4 → rd (c * s) = c * s := by
    intro c k hk hc
    rw [hc]
    exact hrd _ (quarter_mul_isF32 k hk s hs)
  unfold kernel pick
  rw [q (7/4) 7 (by norm_num) (by norm_num), q (3/4) 3 (by norm_num) (by norm_num),
    q (1/4) 1 (by norm_num) (by norm_num), q (5/4) 5 (by norm_num) (by norm_num),
    q (7/2) 14 (by norm_num) (by norm_num), q (5/2) 10 (by norm_num) (by norm_num),
    q 5 20 (by norm_num) (by norm_num)]
  split_ifs
  · exact q (1/2) 2 (by norm_num) (by norm_num)
  · exact q 0 0 (by norm_num) (by norm_num)
  · exact q (3/2) 6 (by norm_num) (by norm_num)
  · exact q 1 4 (by norm_num) (by norm_num)
  · exact q 3 12 (by norm_num) (by norm_num)
  · exact q 2 8 (by norm_num) (by norm_num)
  · exact q 6 24 (by norm_num) (by norm_num)
  · exact q 4 16 (by norm_num) (by norm_num)

/-- Together: the f32 kernel returns a scaled E2M1 value, and no other one is closer to its input. -/
theorem kernel_nearest (rd : ℝ → ℝ) (hrd : ∀ x, IsF32 x → rd x = x) (a s : ℝ) (hs : IsE4M3 s) (h0 : 0 < s)
    (ha : 0 ≤ a) : ∀ l ∈ levels, |a - kernel rd a s| ≤ |a - l * s| := by
  rw [kernel_eq_pick rd hrd a s hs]
  exact pick_nearest a s h0 ha

end IxSpec.QuantE2M1
