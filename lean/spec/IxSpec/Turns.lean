import IxSpec.DraftLoop

/-!
# Chat that keeps its caches between turns

A turn ends inside a step: the stop token may be one of several checked tokens, and single steps may already be under way
behind it. So rows past the end of the answer are in the caches when the next turn starts. They do no harm.
Same assumptions as DraftLoop. The model is written by hand, before the code.
-/
namespace IxSpec.Turns
open IxSpec.DraftLoop

variable {S A E τ : Type*} [DecidableEq A] [DecidableEq τ] (M : Machine S A E τ)

omit [DecidableEq τ] in
theorem feed_append (m : S → A → E) (t : ℕ) (xs ys : List τ) :
    (feed M m t (xs ++ ys)).1 = (feed M (feed M m t xs).1 (t + xs.length) ys).1 := by
  induction xs generalizing m t with
  | nil => simp [feed]
  | cons x xs ih =>
    simp only [List.cons_append, feed, List.length_cons]
    rw [ih, show t + 1 + xs.length = t + (xs.length + 1) by omega]

omit [DecidableEq τ] in
/-- A last step of at most `K` tokens keeps `xs` and throws `ys` away: the memory is good for the text that was kept. -/
theorem good_after_stop {K : ℕ} (hK : 1 ≤ K) (room : Roomy M K) {e : E} {m : S → A → E} {b : List τ}
    (h : Good M e m b) (xs ys : List τ) (hk : ys.length ≤ K) :
    Good M e (feed M m b.length (xs ++ ys)).1 (b ++ xs) := by
  have good := good_prompt M hK room e xs m b h
  rw [feed_append]
  intro s r hr hw
  rw [feed_elsewhere]
  · exact good s r hr hw
  · intro i hi
    rw [List.length_append] at hr hw
    exact room s r (b.length + xs.length + i) (by omega) (by omega)

/-- **Turn 2 on kept caches prints what a full reread prints.** `b ++ xs` is the text so far without its stop token,
`ys` what the last step ran past it, `u ++ [x]` the new tokens: the stop token and the next question. -/
theorem next_turn {K : ℕ} (hK : 1 ≤ K) (room : Roomy M K) (e : E) (x₀ : τ)
    (drafter : (S → A → E) → List τ → List τ) (n : ℕ) (m : S → A → E) (b xs ys u : List τ) (x : τ)
    (hk : ys.length ≤ K) (h : Good M e m b) :
    ∃ k, n ≤ k ∧ loop M K drafter n
        (feed M (feed M m b.length (xs ++ ys)).1 (b ++ xs).length u).1 ((b ++ xs) ++ u) [x]
      = NoLoss.gen (next M e x₀) k (((b ++ xs) ++ u) ++ [x]) :=
  loop_eq_plain M hK room e x₀ drafter n _ _ x
    (good_prompt M hK room e u _ _ (good_after_stop M hK room h xs ys hk))

end IxSpec.Turns
