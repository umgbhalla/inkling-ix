import Mathlib.Data.Nat.Basic
import Mathlib.Tactic.Ring

/-!
# The loop as a pipeline

Layers 6 to 17 run three times per token with the same weights. The usual order finishes a token before the next one
starts, so the weights travel from RAM to the GPU three times per token.

The wave runs token `t` on pass `p` in sweep `t + p`. One sweep then serves three tokens, each on its own pass.
`wave_eq` says that this gives exactly the same values, whatever a pass computes, rounding included.
What it needs is the text: token `t + 1` must be known (or guessed right) before token `t` is finished.
-/

namespace IxSpec.Wave

variable {α : Type*}

/-- What pass `p` of token `t` may read: earlier tokens on the same pass (their keys and values),
and the same token on earlier passes (its messages). -/
structure Net (α : Type*) where
  pass : (t p : ℕ) → (earlier : (s : ℕ) → s < t → α) → (before : (r : ℕ) → r < p → α) → α

/-- One token after the other, one pass after the other. -/
def value (net : Net α) (t p : ℕ) : α :=
  net.pass t p (fun s _ => value net s p) (fun r _ => value net t r)
termination_by (t, p)

/-- The memory after `n` sweeps. Sweep `n` fills all cells with `t + p = n`, reading only what was there before it. -/
def wave (net : Net α) (blank : α) : ℕ → ℕ → ℕ → α
  | 0, _, _ => blank
  | n + 1, t, p =>
    if t + p = n then net.pass t p (fun s _ => wave net blank n s p) (fun r _ => wave net blank n t r)
    else wave net blank n t p

/-- **The wave computes the same values, bit for bit.** -/
theorem wave_eq (net : Net α) (blank : α) (n t p : ℕ) (h : t + p < n) : wave net blank n t p = value net t p := by
  induction n generalizing t p with
  | zero => omega
  | succ n ih =>
    rw [wave]
    split
    · rw [value]
      congr 1
      · funext s hs; exact ih s p (by omega)
      · funext r hr; exact ih t r (by omega)
    · exact ih t p (by omega)

/-- Sweeps for `T` tokens on `P` passes: one per token plus the start-up, in place of `P` per token. -/
theorem sweeps (T P t p : ℕ) (ht : t < T) (hp : p < P) : t + p < T + P - 1 := by omega

/-- A wrong guess costs time, never a wrong value: values of a token depend only on tokens up to it. -/
theorem prefix_only (a b : Net α) (T : ℕ) (h : ∀ t, t < T → a.pass t = b.pass t) (t p : ℕ) (ht : t < T) :
    value a t p = value b t p := by
  induction t using Nat.strong_induction_on generalizing p with
  | _ t iht =>
    induction p using Nat.strong_induction_on with
    | _ p ihp =>
      rw [value, value, h t ht]
      congr 1
      · funext s hs; exact iht s hs p (by omega)
      · funext r hr; exact ihp r hr

end IxSpec.Wave
