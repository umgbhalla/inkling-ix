import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Ring.Finset
/-!
# A3, A4 · softmax with a learned sink, over ℝ

Reference (refmath L16–L17): a = o · σ(lse − z), o = Σ softmax(s)·v, lse = log Σ exp s.
A4: this equals Σ e^s v / (Σ e^s + e^z) — the sink is one extra denominator term.
A3: shifting every logit and the sink logit by any M changes nothing (bounded-max softmax, spec/14 AT-01).
-/
open Finset Real

namespace IxSpec.Softmax

/-- A4 for one output coordinate: N = Σ e^{s_j} v_j, Z = Σ e^{s_j}. -/
theorem sink_denominator (N Z z : ℝ) (hZ : 0 < Z) :
    N / Z * (1 / (1 + exp (-(log Z - z)))) = N / (Z + exp z) := by
  have he : exp (-(log Z - z)) = exp z / Z := by
    rw [neg_sub, exp_sub, exp_log hZ]
  rw [he]
  have hz : 0 < exp z := exp_pos z
  field_simp

/-- A3: shift invariance, sink included. Holds for every M, so any upper bound of the logits works. -/
theorem shift_invariant {ι : Type*} (S : Finset ι) (s v : ι → ℝ) (z M : ℝ) :
    (∑ j ∈ S, exp (s j - M) * v j) / (∑ j ∈ S, exp (s j - M) + exp (z - M))
      = (∑ j ∈ S, exp (s j) * v j) / (∑ j ∈ S, exp (s j) + exp z) := by
  have hc : ∀ x, exp (x - M) = exp x * exp (-M) := fun x => by rw [sub_eq_add_neg, exp_add]
  simp only [hc]
  have h1 : (∑ j ∈ S, exp (s j) * exp (-M) * v j) = (∑ j ∈ S, exp (s j) * v j) * exp (-M) := by
    rw [sum_mul]; refine sum_congr rfl fun j _ => by ring
  rw [h1, ← sum_mul, ← add_mul, mul_div_mul_right _ _ (exp_pos _).ne']

end IxSpec.Softmax
