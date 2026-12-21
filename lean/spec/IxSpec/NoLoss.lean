import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic.Linarith
/-!
# No-loss theorems for the moonshots (spec/18)

* M1: screening. Rows we never read in full cannot be a maximiser.
* M2: bit-identical speculation. Any drafter gives the same tokens as no drafter.
* M3: zero-skip. Columns under a zero input do not change the sum.

These are statements about exact reals and lists. The kernels owe the hypotheses:
an outward-rounded error bound for M1, a batch-invariant `next` for M2, and an
accumulation order in which adding a zero is the identity for M3.
-/
open Finset

namespace IxSpec.NoLoss

/-! ## M1: certified screening -/

section Screen
variable {ι : Type*}

/-- `m` is a maximiser of `s` over the rows satisfying `P`. -/
def IsMaxOn' (s : ι → ℝ) (P : ι → Prop) (m : ι) : Prop :=
  P m ∧ ∀ i, P i → s i ≤ s m

/-- Rows that survive the screen against the pivot `j`. -/
def Survives (lo hi : ι → ℝ) (j i : ι) : Prop := lo j ≤ hi i

/-- M1: the maximisers over the survivors are exactly the maximisers over all rows.
Because the whole set of maximisers is preserved, every tie-break rule is too. -/
theorem screen_sound (s lo hi : ι → ℝ) (hlo : ∀ i, lo i ≤ s i) (hhi : ∀ i, s i ≤ hi i)
    (j m : ι) :
    IsMaxOn' s (Survives lo hi j) m ↔ IsMaxOn' s (fun _ => True) m := by
  constructor
  · rintro ⟨_, hmax⟩
    refine ⟨trivial, fun i _ => ?_⟩
    have hj : s j ≤ s m := hmax j (le_trans (hlo j) (hhi j))
    by_cases hi' : Survives lo hi j i
    · exact hmax i hi'
    · have h1 : hi i < lo j := not_le.mp hi'
      linarith [hhi i, hlo j]
  · rintro ⟨_, hmax⟩
    refine ⟨?_, fun i _ => hmax i trivial⟩
    show lo j ≤ hi m
    linarith [hlo j, hmax j trivial, hhi m]

/-- Bounds survive a monotone cap (here `30 * tanh (x / 30)`), division by a positive
temperature and fixed noise, so M1 also covers seeded Gumbel-max sampling. -/
theorem bounds_transfer (f : ℝ → ℝ) (hf : Monotone f) (T : ℝ) (hT : 0 < T) (g s lo hi : ι → ℝ)
    (hlo : ∀ i, lo i ≤ s i) (hhi : ∀ i, s i ≤ hi i) (i : ι) :
    f (lo i) / T + g i ≤ f (s i) / T + g i ∧ f (s i) / T + g i ≤ f (hi i) / T + g i := by
  constructor
  · have := div_le_div_of_nonneg_right (hf (hlo i)) hT.le
    linarith
  · have := div_le_div_of_nonneg_right (hf (hhi i)) hT.le
    linarith

/-- The screen's error bound: a low-bit row `q`, computed with error at most `ε`,
is within `‖h‖ * ‖w - q‖ + ε` of the true logit. -/
theorem screen_error {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (h w q : E) (computed ε : ℝ) (hε : |computed - inner ℝ h q| ≤ ε) :
    |computed - inner ℝ h w| ≤ ‖h‖ * ‖w - q‖ + ε := by
  have hcs : |inner ℝ h (w - q)| ≤ ‖h‖ * ‖w - q‖ := abs_real_inner_le_norm h (w - q)
  rw [inner_sub_right] at hcs
  rw [abs_le] at *
  constructor <;> linarith [hcs.1, hcs.2, hε.1, hε.2]

end Screen

/-! ## M2: bit-identical speculation -/

section Spec
variable {τ : Type*} [DecidableEq τ]

/-- Plain decoding: `n` tokens, one at a time. `next` includes the seeded noise. -/
def gen (next : List τ → τ) : ℕ → List τ → List τ
  | 0, c => c
  | n + 1, c => gen next n (c ++ [next c])

/-- One speculative step: accept draft tokens while they equal the target's own token,
then emit the target's token. -/
def verify (next : List τ → τ) : List τ → List τ → List τ
  | [], c => c ++ [next c]
  | d :: ds, c => if d = next c then verify next ds (c ++ [d]) else c ++ [next c]

omit [DecidableEq τ] in
theorem gen_add (next : List τ → τ) (a b : ℕ) (c : List τ) :
    gen next b (gen next a c) = gen next (a + b) c := by
  induction a generalizing c with
  | zero => simp [gen]
  | succ a ih => rw [Nat.succ_add]; exact ih _

/-- One step yields at least one token, and exactly what plain decoding yields. -/
theorem verify_eq_gen (next : List τ → τ) (ds c : List τ) :
    ∃ n, 1 ≤ n ∧ verify next ds c = gen next n c := by
  induction ds generalizing c with
  | nil => exact ⟨1, le_rfl, rfl⟩
  | cons d ds ih =>
    by_cases h : d = next c
    · obtain ⟨n, _, hn⟩ := ih (c ++ [d])
      refine ⟨n + 1, Nat.le_add_left 1 n, ?_⟩
      rw [verify, ite_eq_left h, hn, gen, h]
    · exact ⟨1, le_rfl, by rw [verify, ite_eq_right h]; rfl⟩

/-- A whole run, where each step's draft may depend on everything so far. -/
def run (next : List τ → τ) (drafter : List τ → List τ) : ℕ → List τ → List τ
  | 0, c => c
  | k + 1, c => run next drafter k (verify next (drafter c) c)

/-- M2: for every drafter, `k` speculative steps give exactly the tokens of plain
decoding, and at least `k` of them. -/
theorem spec_bit_identical (next : List τ → τ) (drafter : List τ → List τ) (k : ℕ) (c : List τ) :
    ∃ n, k ≤ n ∧ run next drafter k c = gen next n c := by
  induction k generalizing c with
  | zero => exact ⟨0, le_rfl, rfl⟩
  | succ k ih =>
    obtain ⟨a, ha, hv⟩ := verify_eq_gen next (drafter c) c
    obtain ⟨b, hb, hr⟩ := ih (verify next (drafter c) c)
    refine ⟨a + b, by omega, ?_⟩
    rw [run, hr, hv, gen_add]

end Spec

/-! ## M3: zero-skip -/

/-- M3: reading only the columns with a nonzero input gives the same sum. -/
theorem zero_skip {κ : Type*} [Fintype κ] (w x : κ → ℝ) :
    ∑ k with x k ≠ 0, w k * x k = ∑ k, w k * x k := by
  apply Finset.sum_filter_of_ne
  intro k _ hk hx
  exact hk (by rw [hx, mul_zero])

/-- M3 for floats. `step` is any accumulate operation (fma with its real rounding);
no algebraic law is assumed. If a skippable column leaves every reachable accumulator
unchanged, a fixed-order chain over the kept columns gives identical bits.

For IEEE fma the invariant is "`acc` is not -0": a chain started at +0 keeps it under
round-to-nearest, and `fma(w, ±0, acc) = acc` for finite `w` and such `acc`. -/
theorem zero_skip_float {α κ : Type*} (step : α → κ → α) (keep : κ → Bool) (Inv : α → Prop)
    (hinv : ∀ a k, Inv a → Inv (step a k))
    (hskip : ∀ a k, Inv a → keep k = false → step a k = a)
    (ks : List κ) (a : α) (ha : Inv a) :
    (ks.filter keep).foldl step a = ks.foldl step a := by
  induction ks generalizing a with
  | nil => rfl
  | cons k ks ih =>
    cases hk : keep k with
    | true => simpa [List.filter_cons, hk] using ih _ (hinv a k ha)
    | false => simpa [List.filter_cons, hk, hskip a k ha hk] using ih a ha

end IxSpec.NoLoss
