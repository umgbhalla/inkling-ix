import IxSpec.NoLoss
import Mathlib.Order.Monotone.Basic
import Mathlib.Tactic.NormNum

/-!
# The output head's screen, with a temperature and noise

Sampling picks the row with the highest `score = cap(logit) / T + noise`. The noise is a fixed function of the row, the
position and the seed. The screen knows only an interval for each logit, and drops a row whose best case is below the
worst case of another row, each with its own noise.

Assumed, not proved here:
* the interval of each logit is right (SumError.lean for the method),
* the computed cap, `30 * tanh(x / 30)`, is within `e` of a function that never falls. The computed tanh itself may fall by a
  few units in the last place, so the ends of the interval get a margin of `2 e`,
* rounding never swaps two numbers (true of correct rounding, also when tiny numbers are flushed to zero),
* the screen, the exact scores and the fallback use the same expression and the same noise,
* all numbers are finite. The kernel reads every row in full otherwise.
Nothing is assumed about the noise, so this says nothing about whether it has the right distribution.
-/
namespace IxSpec.NoisyScreen
open IxSpec.NoLoss

/-- The score as computed: scale, round, add the noise, round. -/
def score (fl : ℝ → ℝ) (invT g x : ℝ) : ℝ := fl (fl (x * invT) + g)

theorem score_mono {fl : ℝ → ℝ} (hfl : Monotone fl) {invT : ℝ} (hT : 0 ≤ invT) (g : ℝ) : Monotone (score fl invT g) :=
  fun _ _ h => hfl (add_le_add (hfl (mul_le_mul_of_nonneg_right h hT)) le_rfl)

/-- A computed cap that is within `e` of a rising function is itself rising, up to `2 e`. `F`: the numbers it is used on. -/
theorem cap_margin {C κ : ℝ → ℝ} {F : ℝ → Prop} {e m : ℝ} (hκ : Monotone κ) (hC : ∀ x, F x → |C x - κ x| ≤ e)
    (hm : 2 * e ≤ m) {x y : ℝ} (hx : F x) (hy : F y) (h : x ≤ y) : C x - m ≤ C y := by
  have h1 := abs_le.mp (hC x hx)
  have h2 := abs_le.mp (hC y hy)
  linarith [hκ h, h1.2, h2.1]

variable {ι : Type*}

/-- The score of every row lies between the scores of its two ends. -/
theorem score_between {fl C κ : ℝ → ℝ} {F : ℝ → Prop} {invT e m : ℝ} (hfl : Monotone fl) (hT : 0 ≤ invT)
    (hκ : Monotone κ) (hC : ∀ x, F x → |C x - κ x| ≤ e) (hm : 2 * e ≤ m)
    (g z lo hi low high : ι → ℝ) (hz : ∀ i, F (z i)) (hFlo : ∀ i, F (lo i)) (hFhi : ∀ i, F (hi i))
    (hlo : ∀ i, lo i ≤ z i) (hhi : ∀ i, z i ≤ hi i)
    (hlow : ∀ i, low i ≤ C (lo i) - m) (hhigh : ∀ i, C (hi i) + m ≤ high i) (i : ι) :
    score fl invT (g i) (low i) ≤ score fl invT (g i) (C (z i)) ∧
      score fl invT (g i) (C (z i)) ≤ score fl invT (g i) (high i) := by
  have a := cap_margin hκ hC hm (hFlo i) (hz i) (hlo i)
  have b := cap_margin hκ hC hm (hz i) (hFhi i) (hhi i)
  exact ⟨score_mono hfl hT _ (by linarith [hlow i]), score_mono hfl hT _ (by linarith [hhigh i])⟩

/-- **A dropped row loses, even with its own noise.** `j` is any row, in the kernel the one with the best worst case. -/
theorem dropped_loses {fl C κ : ℝ → ℝ} {F : ℝ → Prop} {invT e m : ℝ} (hfl : Monotone fl) (hT : 0 ≤ invT)
    (hκ : Monotone κ) (hC : ∀ x, F x → |C x - κ x| ≤ e) (hm : 2 * e ≤ m)
    (g z lo hi low high : ι → ℝ) (hz : ∀ i, F (z i)) (hFlo : ∀ i, F (lo i)) (hFhi : ∀ i, F (hi i))
    (hlo : ∀ i, lo i ≤ z i) (hhi : ∀ i, z i ≤ hi i)
    (hlow : ∀ i, low i ≤ C (lo i) - m) (hhigh : ∀ i, C (hi i) + m ≤ high i) (i j : ι)
    (drop : score fl invT (g i) (high i) < score fl invT (g j) (low j)) :
    score fl invT (g i) (C (z i)) < score fl invT (g j) (C (z j)) := by
  have b := score_between hfl hT hκ hC hm g z lo hi low high hz hFlo hFhi hlo hhi hlow hhigh
  linarith [(b i).2, (b j).1]

/-- **The noisy screen changes nothing.** The best rows among those kept are exactly the best rows of all, so the rule for
ties, lowest id first, picks the same token as reading every row. -/
theorem noisy_screen {fl C κ : ℝ → ℝ} {F : ℝ → Prop} {invT e m : ℝ} (hfl : Monotone fl) (hT : 0 ≤ invT)
    (hκ : Monotone κ) (hC : ∀ x, F x → |C x - κ x| ≤ e) (hm : 2 * e ≤ m)
    (g z lo hi low high : ι → ℝ) (hz : ∀ i, F (z i)) (hFlo : ∀ i, F (lo i)) (hFhi : ∀ i, F (hi i))
    (hlo : ∀ i, lo i ≤ z i) (hhi : ∀ i, z i ≤ hi i)
    (hlow : ∀ i, low i ≤ C (lo i) - m) (hhigh : ∀ i, C (hi i) + m ≤ high i) (j w : ι) :
    IsMaxOn' (fun i => score fl invT (g i) (C (z i)))
        (Survives (fun i => score fl invT (g i) (low i)) (fun i => score fl invT (g i) (high i)) j) w
      ↔ IsMaxOn' (fun i => score fl invT (g i) (C (z i))) (fun _ => True) w := by
  have b := score_between hfl hT hκ hC hm g z lo hi low high hz hFlo hFhi hlo hhi hlow hhigh
  exact screen_sound _ _ _ (fun i => (b i).1) (fun i => (b i).2) j w

/-- The margin in the kernel, `16 * 2^-23 * 30`, is enough if tanh is within 5 units in the last place (Apple's Metal
specification, table 8.1) and the product with 30 is off by at most one unit, whichever way the GPU rounds. A unit is at most
`2^-23` for tanh, whose value is at most 1, and `2^-19` for a cap of at most 30. Rounding `x / 30` is part of the rising function. -/
theorem margin_enough : 2 * (30 * (5 * (2 : ℝ)⁻¹ ^ 23) + (2 : ℝ)⁻¹ ^ 19) ≤ 16 * (2 : ℝ)⁻¹ ^ 23 * 30 := by norm_num

end IxSpec.NoisyScreen
