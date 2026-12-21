import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Tactic.Linarith
/-!
# L2 · speculative rejection sampling over a finite type

Leviathan–Chen rejection sampling: propose `y ~ q`, accept with probability
`min 1 (p y / q y)`, otherwise resample from the residual
`r(x) = max (p x - q x) 0 / Z`, where `Z = ∑ y, max (p y - q y) 0 = Pr(reject)`.

This proves the output distribution is exactly the target `p` for any nonnegative
drafter `q`. The statement is over ℝ, so no floating-point laws are assumed.
-/
open Finset

namespace IxSpec.Speculation

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- Probability mass accepted at token `x`: `q x · min(1, p x / q x)`. -/
noncomputable def accepted (p q : ι → ℝ) (x : ι) : ℝ :=
  q x * min 1 (p x / q x)

/-- Residual distribution after rejection. -/
noncomputable def residual (p q : ι → ℝ) (x : ι) : ℝ :=
  max (p x - q x) 0 / ∑ y, max (p y - q y) 0

omit [Fintype ι] [DecidableEq ι] in
/-- The accepted mass equals `min (p x) (q x)` for nonnegative `p, q`
(with the convention `0/0 = 0` matching the accepted branch at a zero drafter mass). -/
theorem accepted_eq_min (p q : ι → ℝ) (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x) (x : ι) :
    accepted p q x = min (p x) (q x) := by
  by_cases hqx : q x = 0
  · rw [accepted, hqx, zero_mul, min_eq_right (hp x)]
  · have hqpos : 0 < q x := lt_of_le_of_ne (hq x) (Ne.symm hqx)
    by_cases hle : p x ≤ q x
    · have hratio : p x / q x ≤ 1 := (div_le_one hqpos).mpr hle
      rw [accepted, min_eq_right hratio, min_eq_left hle]
      field_simp [hqx]
    · have hge : q x ≤ p x := le_of_lt (lt_of_not_ge hle)
      have hratio : 1 ≤ p x / q x := (one_le_div hqpos).mpr hge
      rw [accepted, min_eq_left hratio, min_eq_right hge, mul_one]

/-- L2: rejection sampling with residual resampling reproduces the target
distribution exactly, for every nonnegative drafter `q`. -/
theorem rejection_exact (p q : ι → ℝ) (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hZ : (∑ y, max (p y - q y) 0) ≠ 0) (x : ι) :
    accepted p q x + (∑ y, max (p y - q y) 0) * residual p q x = p x := by
  rw [accepted_eq_min p q hp hq]
  unfold residual
  rw [div_eq_mul_inv, mul_left_comm, mul_inv_cancel₀ hZ, mul_one]
  by_cases hle : p x ≤ q x
  · rw [min_eq_left hle, max_eq_right (by linarith : p x - q x ≤ 0)]
    simp
  · have hge : q x ≤ p x := le_of_lt (lt_of_not_ge hle)
    rw [min_eq_right hge, max_eq_left (sub_nonneg.mpr hge)]
    ring

end IxSpec.Speculation
