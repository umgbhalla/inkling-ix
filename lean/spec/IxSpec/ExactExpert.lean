import IxSpec.QuantE2M1
/-!
# A 4-bit expert sum is an exact 64-bit integer

Layers 0 to 19 multiply 4-bit inputs by 4-bit weights. Per block of 16 columns there is one E4M3 scale for the inputs
and one for the weights. So every product lies on one fixed grid of step 2^-20, and the whole sum of at most
144 blocks is a whole number of steps that fits in a signed 64-bit integer, for every input and every weight.

Then the order of additions cannot matter. The factor amax / 1536 of the input row and amax / denominator of the expert
are left out here. They multiply the finished sum.

This is about the arithmetic. No kernel uses it yet.
-/
namespace IxSpec.ExactExpert
open QuantE2M1 Finset

/-- An E4M3 scale is a whole number of steps of 2^-9, at most 245760 of them. -/
theorem scale_grid (s : ℝ) (hs : IsE4M3 s) : ∃ n : ℕ, n ≤ 245760 ∧ s = n * (2 : ℝ) ^ (-9 : ℤ) := by
  obtain ⟨m, e, hm, h1, h2, rfl⟩ := hs
  obtain ⟨j, hj⟩ : ∃ j : ℕ, e = (j : ℤ) - 9 := ⟨(e + 9).toNat, by omega⟩
  have hj' : j ≤ 14 := by omega
  refine ⟨m * 2 ^ j, ?_, ?_⟩
  · calc m * 2 ^ j ≤ 15 * 2 ^ 14 := Nat.mul_le_mul (by omega) (Nat.pow_le_pow_right (by norm_num) hj')
      _ = 245760 := by norm_num
  · subst hj
    push_cast
    rw [sub_eq_add_neg, zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0), zpow_natCast]
    ring

/-- One layer row: `cx`, `cw` are twice the signed 4-bit values, `nx`, `nw` the scales in steps of 2^-9. -/
structure Row (B : ℕ) where
  cx : Fin B → Fin 16 → ℤ
  cw : Fin B → Fin 16 → ℤ
  nx : Fin B → ℕ
  nw : Fin B → ℕ
  hcx : ∀ b k, |cx b k| ≤ 12
  hcw : ∀ b k, |cw b k| ≤ 12
  hnx : ∀ b, nx b ≤ 245760
  hnw : ∀ b, nw b ≤ 245760

variable {B : ℕ} (r : Row B)

/-- What block b adds, in steps of 2^-20. -/
def Row.block (b : Fin B) : ℤ := (r.nx b * r.nw b : ℤ) * ∑ k, r.cx b k * r.cw b k

def Row.total : ℤ := ∑ b, r.block b

/-- The integer total is the exact real sum of all products. -/
theorem total_is_exact :
    ∑ b, ∑ k, ((r.cx b k : ℝ) / 2 * (r.nx b * (2 : ℝ) ^ (-9 : ℤ))) * ((r.cw b k : ℝ) / 2 * (r.nw b * (2 : ℝ) ^ (-9 : ℤ)))
      = (r.total : ℝ) * (2 : ℝ) ^ (-20 : ℤ) := by
  unfold Row.total Row.block
  push_cast
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun k _ => ?_
  norm_num [zpow_neg]
  ring

theorem codes_bound (b : Fin B) : |∑ k, r.cx b k * r.cw b k| ≤ 2304 := by
  calc |∑ k, r.cx b k * r.cw b k| ≤ ∑ k, |r.cx b k * r.cw b k| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _k : Fin 16, (144 : ℤ) := by
        refine Finset.sum_le_sum fun k _ => ?_
        rw [abs_mul]
        calc |r.cx b k| * |r.cw b k| ≤ 12 * 12 := mul_le_mul (r.hcx b k) (r.hcw b k) (abs_nonneg _) (by norm_num)
          _ = 144 := by norm_num
    _ = 2304 := by simp

theorem block_bound (b : Fin B) : |r.block b| ≤ 245760 * 245760 * 2304 := by
  unfold Row.block
  rw [abs_mul]
  have h1 : (r.nx b : ℤ) ≤ 245760 := by exact_mod_cast r.hnx b
  have h2 : (r.nw b : ℤ) ≤ 245760 := by exact_mod_cast r.hnw b
  have h : |(r.nx b * r.nw b : ℤ)| ≤ 245760 * 245760 := by
    rw [abs_of_nonneg (by positivity)]
    exact mul_le_mul h1 h2 (by positivity) (by norm_num)
  exact mul_le_mul h (codes_bound r b) (abs_nonneg _) (by norm_num)

/-- The sum over any set of blocks, and so every partial sum in any order, is below 2^55. -/
theorem partial_bound (hB : B ≤ 144) (s : Finset (Fin B)) : |∑ b ∈ s, r.block b| < 2 ^ 55 := by
  have hc : (s.card : ℤ) ≤ 144 := by
    have := s.card_le_univ
    simp only [Fintype.card_fin] at this
    exact_mod_cast this.trans hB
  calc |∑ b ∈ s, r.block b| ≤ ∑ b ∈ s, |r.block b| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ _b ∈ s, (245760 * 245760 * 2304 : ℤ) := Finset.sum_le_sum fun b _ => block_bound r b
    _ = s.card * (245760 * 245760 * 2304) := by simp
    _ ≤ 144 * (245760 * 245760 * 2304) := by nlinarith
    _ < 2 ^ 55 := by norm_num

/-- 64-bit machine addition over the blocks, in any order, gives the exact total. -/
theorem int64_any_order (hB : B ≤ 144) (order : List (Fin B)) (h : order.Perm (List.finRange B)) :
    (order.foldl (fun acc b => acc + BitVec.ofInt 64 (r.block b)) 0).toInt = r.total := by
  have fold : ∀ (l : List (Fin B)) (z : ℤ),
      l.foldl (fun acc b => acc + BitVec.ofInt 64 (r.block b)) (BitVec.ofInt 64 z) = BitVec.ofInt 64 (z + (l.map r.block).sum) := by
    intro l
    induction l with
    | nil => intro z; simp
    | cons b l ih => intro z; simp only [List.foldl_cons, List.map_cons, List.sum_cons]; rw [← BitVec.ofInt_add, ih, add_assoc]
  have hsum : (order.map r.block).sum = r.total := by
    rw [(h.map r.block).sum_eq]
    simp [Row.total, Fin.sum_univ_def]
  have h0 : (0 : BitVec 64) = BitVec.ofInt 64 0 := by simp
  rw [h0, fold, zero_add, hsum, BitVec.toInt_ofInt]
  have hb := partial_bound r hB Finset.univ
  change |r.total| < 2 ^ 55 at hb
  rw [abs_lt] at hb
  apply Int.bmod_eq_of_le <;> norm_num <;> omega

/-- One block's term, as a real number, is an f32 value: nothing is lost before blocks are added. -/
theorem block_isF32 (sx sw : ℝ) (hx : IsE4M3 sx) (hw : IsE4M3 sw) (i : ℕ) (hi : i ≤ 2304) :
    IsF32 (sx * sw * (i / 4)) := by
  obtain ⟨m, e, hm, h1, h2, rfl⟩ := hx
  obtain ⟨n, f, hn, h3, h4, rfl⟩ := hw
  refine ⟨m * n * i, e + f - 2, ?_, by omega, by omega, ?_⟩
  · calc m * n * i ≤ 15 * 15 * 2304 := Nat.mul_le_mul (Nat.mul_le_mul (by omega) (by omega)) hi
      _ < 2 ^ 24 := by norm_num
  · rw [zpow_sub₀ (by norm_num : (2 : ℝ) ≠ 0), zpow_add₀ (by norm_num : (2 : ℝ) ≠ 0)]
    push_cast
    ring

end IxSpec.ExactExpert
