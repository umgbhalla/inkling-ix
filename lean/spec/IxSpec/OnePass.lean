import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Attention in one pass

The usual softmax first looks for the largest score and subtracts it, so that `exp` cannot overflow.
The model clips queries, keys and the distance bonus, so its scores are bounded.
Then the first pass is not needed.

These are statements about real numbers. Rounding differs, so a kernel that uses this needs a loss test.
-/

namespace IxSpec.OnePass

open Finset Real

variable {ι : Type*} (keys : Finset ι) (s v : ι → ℝ)

/-- Subtracting any number from all scores does not change the weighted average. -/
theorem no_shift (top : ℝ) :
    (∑ j ∈ keys, exp (s j - top) * v j) / ∑ j ∈ keys, exp (s j - top)
      = (∑ j ∈ keys, exp (s j) * v j) / ∑ j ∈ keys, exp (s j) := by
  have h : ∀ j, exp (s j - top) = exp (-top) * exp (s j) := fun j => by
    rw [← exp_add]; ring_nf
  simp_rw [h, mul_assoc, ← mul_sum]
  exact mul_div_mul_left _ _ (exp_pos _).ne'

/-- A dot product is at most the product of the two clip limits. -/
theorem dot_le (q k : ι → ℝ) {a b : ℝ} (ha : 0 ≤ a) (hb : 0 ≤ b)
    (hq : ∑ i ∈ keys, q i ^ 2 ≤ a ^ 2) (hk : ∑ i ∈ keys, k i ^ 2 ≤ b ^ 2) :
    |∑ i ∈ keys, q i * k i| ≤ a * b := by
  apply abs_le_of_sq_le_sq _ (mul_nonneg ha hb)
  calc (∑ i ∈ keys, q i * k i) ^ 2
      ≤ (∑ i ∈ keys, q i ^ 2) * ∑ i ∈ keys, k i ^ 2 := sum_mul_sq_le_sq_mul_sq _ _ _
    _ ≤ a ^ 2 * b ^ 2 := mul_le_mul hq hk (sum_nonneg fun _ _ => sq_nonneg _) (sq_nonneg a)
    _ = (a * b) ^ 2 := by ring

/-- Every partial sum stays below (number of keys) × exp(largest score) × (largest value). -/
theorem sum_le {S V : ℝ} (hs : ∀ j ∈ keys, s j ≤ S) (hv : ∀ j ∈ keys, |v j| ≤ V) :
    |∑ j ∈ keys, exp (s j) * v j| ≤ keys.card * (exp S * V) := by
  calc |∑ j ∈ keys, exp (s j) * v j| ≤ ∑ j ∈ keys, |exp (s j) * v j| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ _j ∈ keys, exp S * V := sum_le_sum fun j hj => by
        rw [abs_mul, abs_of_pos (exp_pos _)]
        exact mul_le_mul (exp_le_exp.2 (hs j hj)) (hv j hj) (abs_nonneg _) (exp_pos _).le
    _ = keys.card * (exp S * V) := by simp

end IxSpec.OnePass
