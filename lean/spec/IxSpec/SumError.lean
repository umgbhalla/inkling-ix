import IxSpec.NoLoss
/-!
# Rounding error of a sum, for any reduction order

A kernel adds terms along some tree: a chain, SIMD lanes then a reduce, split rows.
The bound depends only on the tree's depth and size, so one theorem covers every layout.

`u` is the relative rounding error of one addition (2^-24 for fp32, round to nearest).
`η` is the largest value flushed to zero (2^-126 for fp32 on this GPU). Leaves are the
products; bf16 × bf16 is exact in fp32 unless it underflows.
-/
namespace IxSpec.SumError

/-- A reduction tree. Each node carries the value the hardware stored there. -/
inductive Tree where
  | leaf (t : ℝ)
  | node (l r : Tree) (stored : ℝ)

namespace Tree

def val : Tree → ℝ
  | leaf t => t
  | node _ _ v => v

def exact : Tree → ℝ
  | leaf t => t
  | node l r _ => l.exact + r.exact

def absSum : Tree → ℝ
  | leaf t => |t|
  | node l r _ => l.absSum + r.absSum

def depth : Tree → ℕ
  | leaf _ => 0
  | node l r _ => max l.depth r.depth + 1

def adds : Tree → ℕ
  | leaf _ => 0
  | node l r _ => l.adds + r.adds + 1

/-- Every stored value is a correctly rounded or flushed sum of its children. -/
def Rounded (u η : ℝ) : Tree → Prop
  | leaf _ => True
  | node l r v => l.Rounded u η ∧ r.Rounded u η ∧ |v - (l.val + r.val)| ≤ u * |l.val + r.val| + η

theorem absSum_nonneg : ∀ t : Tree, 0 ≤ t.absSum
  | leaf t => abs_nonneg t
  | node l r _ => add_nonneg l.absSum_nonneg r.absSum_nonneg

theorem abs_exact_le : ∀ t : Tree, |t.exact| ≤ t.absSum
  | leaf _ => le_rfl
  | node l r _ => (abs_add_le _ _).trans (add_le_add l.abs_exact_le r.abs_exact_le)

/-- The stored total is within this distance of the exact sum, whatever the order. -/
theorem error_bound (u η : ℝ) (hu : 0 ≤ u) (hη : 0 ≤ η) :
    ∀ t : Tree, t.Rounded u η →
      |t.val - t.exact| ≤ ((1 + u) ^ t.depth - 1) * t.absSum + (1 + u) ^ t.depth * (t.adds * η)
  | leaf t, _ => by simp [val, exact, depth, adds]
  | node l r v, ⟨hl, hr, hv⟩ => by
    have el := error_bound u η hu hη l hl
    have er := error_bound u η hu hη r hr
    have h1 : (1 : ℝ) ≤ 1 + u := by linarith
    set G := (1 + u) ^ max l.depth r.depth with hG
    have gl : (1 + u) ^ l.depth ≤ G := pow_le_pow_right₀ h1 (le_max_left _ _)
    have gr : (1 + u) ^ r.depth ≤ G := pow_le_pow_right₀ h1 (le_max_right _ _)
    have g1 : 1 ≤ G := one_le_pow₀ h1
    have al := l.absSum_nonneg
    have ar := r.absSum_nonneg
    have nl : 0 ≤ (l.adds : ℝ) * η := by positivity
    have nr : 0 ≤ (r.adds : ℝ) * η := by positivity
    have el' : |l.val - l.exact| ≤ (G - 1) * l.absSum + G * (l.adds * η) :=
      el.trans (add_le_add (mul_le_mul_of_nonneg_right (by linarith) al)
        (mul_le_mul_of_nonneg_right gl nl))
    have er' : |r.val - r.exact| ≤ (G - 1) * r.absSum + G * (r.adds * η) :=
      er.trans (add_le_add (mul_le_mul_of_nonneg_right (by linarith) ar)
        (mul_le_mul_of_nonneg_right gr nr))
    set D := |l.val - l.exact| + |r.val - r.exact| with hD
    have hsum : |(l.val + r.val) - (l.exact + r.exact)| ≤ D := by
      rw [show (l.val + r.val) - (l.exact + r.exact)
        = (l.val - l.exact) + (r.val - r.exact) by ring]
      exact abs_add_le _ _
    have hE : |l.exact + r.exact| ≤ l.absSum + r.absSum := (node l r v).abs_exact_le
    have hS : |l.val + r.val| ≤ D + (l.absSum + r.absSum) := by
      have := abs_add_le ((l.val + r.val) - (l.exact + r.exact)) (l.exact + r.exact)
      rw [sub_add_cancel] at this
      linarith
    have hstep : |v - (l.exact + r.exact)| ≤ (u * |l.val + r.val| + η) + D := by
      have := abs_add_le (v - (l.val + r.val)) ((l.val + r.val) - (l.exact + r.exact))
      rw [sub_add_sub_cancel] at this
      linarith
    have huS := mul_le_mul_of_nonneg_left hS hu
    have hDle : D ≤ (G - 1) * (l.absSum + r.absSum) + G * ((l.adds + r.adds) * η) := by
      rw [hD]; linarith [el', er']
    have huD := mul_le_mul_of_nonneg_left hDle (by linarith : 0 ≤ 1 + u)
    have hη' : η ≤ G * (1 + u) * η := by
      have : 1 ≤ G * (1 + u) := one_le_mul_of_one_le_of_one_le g1 h1
      nlinarith
    show |v - (l.exact + r.exact)| ≤ ((1 + u) ^ (max l.depth r.depth + 1) - 1)
      * (l.absSum + r.absSum) + (1 + u) ^ (max l.depth r.depth + 1)
      * (((l.adds + r.adds + 1 : ℕ) : ℝ) * η)
    rw [pow_succ, ← hG]
    push_cast
    nlinarith [huS, huD, hstep, hη']

end Tree

open NoLoss in
/-- The certified head on real hardware. `full i` is the logit the ordinary kernel would
store, rounding included. If the screen's radius covers the weight error, the screen's
rounding and the full kernel's rounding, then the survivors contain exactly the rows
that win under the ordinary kernel. -/
theorem certified_head {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (h : E) (w q : ι → E) (screen full radius εs εf : ι → ℝ)
    (hs : ∀ i, |screen i - inner ℝ h (q i)| ≤ εs i)
    (hf : ∀ i, |full i - inner ℝ h (w i)| ≤ εf i)
    (hr : ∀ i, ‖h‖ * ‖w i - q i‖ + εs i + εf i ≤ radius i) (j m : ι) :
    IsMaxOn' full (Survives (fun i => screen i - radius i) (fun i => screen i + radius i) j) m
      ↔ IsMaxOn' full (fun _ => True) m := by
  have key : ∀ i, |screen i - full i| ≤ radius i := fun i => by
    have a := screen_error h (w i) (q i) (screen i) (εs i) (hs i)
    have b := hf i
    have c := hr i
    rw [abs_le] at *
    constructor <;> linarith [a.1, a.2, b.1, b.2]
  exact screen_sound full _ _ (fun i => by have := (abs_le.mp (key i)).2; linarith)
    (fun i => by have := (abs_le.mp (key i)).1; linarith) j m

end IxSpec.SumError
