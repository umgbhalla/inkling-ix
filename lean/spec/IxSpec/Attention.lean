import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-! Attention cut into tiles, as in FlashAttention, for this model's formula: scores, softmax, a sink, a weighted sum.

Part 1 is about real numbers: which rearrangements keep the result.
Part 2 is about bits: it holds for any step function, so also for rounded additions. -/

namespace IxSpec.Attention

open Real

-- ---------------------------------------------------------------- 1. real numbers

/-- What a tile hands to the next one: the largest score, and both sums scaled by it. One value channel. -/
structure Tile where
  top : ℝ
  z : ℝ
  acc : ℝ

def none : Tile := ⟨0, 0, 0⟩
def one (score value : ℝ) : Tile := ⟨score, 1, value⟩

/-- Joining two tiles: rescale both to the larger top. -/
noncomputable def join (a b : Tile) : Tile :=
  let m := max a.top b.top
  ⟨m, exp (a.top - m) * a.z + exp (b.top - m) * b.z, exp (a.top - m) * a.acc + exp (b.top - m) * b.acc⟩

/-- The sums a tile stands for, without scaling. -/
noncomputable def mass (t : Tile) : ℝ := exp t.top * t.z
noncomputable def total (t : Tile) : ℝ := exp t.top * t.acc

theorem rescale (a m x : ℝ) : exp m * (exp (a - m) * x) = exp a * x := by
  rw [← mul_assoc, ← exp_add, add_sub_cancel]

theorem mass_join (a b : Tile) : mass (join a b) = mass a + mass b := by
  simp only [mass, join, mul_add, rescale]

theorem total_join (a b : Tile) : total (join a b) = total a + total b := by
  simp only [total, join, mul_add, rescale]

/-- One pass over (score, value) pairs. -/
noncomputable def run (t : Tile) (keys : List (ℝ × ℝ)) : Tile := keys.foldl (fun t k => join t (one k.1 k.2)) t

theorem mass_run (keys : List (ℝ × ℝ)) (t : Tile) : mass (run t keys) = mass t + (keys.map fun k => exp k.1).sum := by
  induction keys generalizing t with
  | nil => simp [run]
  | cons k ks ih =>
    have h := ih (join t (one k.1 k.2))
    simp only [run, List.foldl_cons, List.map_cons, List.sum_cons] at h ⊢
    rw [h, mass_join, add_assoc]; simp [mass, one]

theorem total_run (keys : List (ℝ × ℝ)) (t : Tile) :
    total (run t keys) = total t + (keys.map fun k => exp k.1 * k.2).sum := by
  induction keys generalizing t with
  | nil => simp [run]
  | cons k ks ih =>
    have h := ih (join t (one k.1 k.2))
    simp only [run, List.foldl_cons, List.map_cons, List.sum_cons] at h ⊢
    rw [h, total_join, add_assoc]; simp [total, one]

noncomputable def sigmoid (x : ℝ) : ℝ := 1 / (1 + exp (-x))

/-- What our kernel computes at the end of a head. -/
noncomputable def out (sink : ℝ) (t : Tile) : ℝ := t.acc / t.z * sigmoid (t.top + log t.z - sink)

/-- The sink is one more key, with value 0. So a division, a logarithm and a sigmoid become one division. -/
theorem sink_is_a_key (sink : ℝ) (t : Tile) (hz : 0 < t.z) : out sink t = total t / (mass t + exp sink) := by
  have e : exp (-(t.top + log t.z - sink)) = exp sink / (exp t.top * t.z) := by
    rw [show -(t.top + log t.z - sink) = sink - (t.top + log t.z) by ring, exp_sub, exp_add, exp_log hz]
  have ht := exp_pos t.top
  have hs := exp_pos sink
  rw [out, sigmoid, e, total, mass]
  field_simp

/-- **End state.** One pass with rescaling gives softmax attention with a sink. -/
theorem end_state (sink : ℝ) (keys : List (ℝ × ℝ)) (h : keys ≠ []) :
    out sink (run none keys) = (keys.map fun k => exp k.1 * k.2).sum / ((keys.map fun k => exp k.1).sum + exp sink) := by
  have hm := mass_run keys none
  have ht := total_run keys none
  simp only [mass, total, none, mul_zero, zero_add] at hm ht
  have pos : 0 < (keys.map fun k => exp k.1).sum := by
    apply List.sum_pos
    · intro x hx; obtain ⟨k, _, rfl⟩ := List.mem_map.1 hx; exact exp_pos _
    · simpa using h
  have hz : 0 < (run none keys).z := by
    rw [← hm] at pos; exact (mul_pos_iff_of_pos_left (exp_pos _)).1 pos
  rw [sink_is_a_key sink _ hz, total, mass]
  simp only [none]
  rw [ht, hm]

/-- Tiles may take the keys in any order. -/
theorem any_order (sink : ℝ) {a b : List (ℝ × ℝ)} (h : a.Perm b) (ha : a ≠ []) :
    out sink (run none a) = out sink (run none b) := by
  have hb : b ≠ [] := fun e => ha (by simpa [e] using h)
  rw [end_state sink a ha, end_state sink b hb, (h.map _).sum_eq, (h.map _).sum_eq]

-- ---------------------------------------------------------------- 2. bits

/-- **Shared reads keep every bit.** Many tokens walk over the same keys together. Each takes only the keys of its own chain
and window. Each ends in the state it reaches alone, whatever the step does, rounding included. -/
theorem shared_reads {T κ α : Type*} (mine : T → κ → Bool) (step : T → α → κ → α) (keys : List κ) (s : T → α) :
    keys.foldl (fun s k t => if mine t k then step t (s t) k else s t) s
      = fun t => (keys.filter (mine t)).foldl (step t) (s t) := by
  induction keys generalizing s with
  | nil => rfl
  | cons k ks ih =>
    rw [List.foldl_cons, ih]
    funext t
    by_cases h : mine t k <;> simp [h]

/-- Chain c of a token holds the keys first + c, first + c + 8, ... Another token has the same chains
exactly when its window starts a multiple of 8 later. -/
theorem same_chain (first d j : ℕ) (h : first + 8 * d ≤ j) : (j - (first + 8 * d)) % 8 = (j - first) % 8 := by omega

/-- For neighbours the chain number moves by one. -/
theorem next_chain (first j : ℕ) (h : first + 1 ≤ j) : (j - (first + 1)) % 8 = ((j - first) % 8 + 7) % 8 := by omega

end IxSpec.Attention
