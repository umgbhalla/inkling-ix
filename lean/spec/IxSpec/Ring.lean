import Mathlib.Data.Nat.ModEq
/-!
# S2 · ring buffer sizing

Position `a` is stored at slot `a % R`. Any set of positions spanning fewer than `R` consecutive
positions maps to distinct slots. A window of 1024 keys, plus a prefill chunk of C new positions and
k speculative positions, spans 1023 + C + k + 1 positions, so R ≥ 1024 + C + k − 1 + 1 suffices;
`ring_tight` shows one less collides.
-/
namespace IxSpec.Ring

theorem ring_distinct {R a b : Nat} (hab : a ≤ b) (hlt : b - a < R) (h : a % R = b % R) :
    a = b := by
  have hd : R ∣ b - a := (Nat.modEq_iff_dvd' hab).mp h
  have := Nat.eq_zero_of_dvd_of_lt hd hlt
  omega

/-- Positions `a` and `a + R` collide, so a span of R + 1 positions needs more than R slots. -/
theorem ring_tight (R a : Nat) : (a + R) % R = a % R := Nat.add_mod_right a R

/-- S2: with ring size R ≥ 1023 + C + k + 1, every key in the window of query i
    and every position written while serving it ([i − 1023, i + C + k]) get distinct slots. -/
theorem window_safe {R C k i a b : Nat} (hR : 1023 + C + k + 1 ≤ R)
    (ha : i - 1023 ≤ a) (hb : b ≤ i + C + k) (hab : a ≤ b) (h : a % R = b % R) : a = b :=
  ring_distinct hab (by omega) h

end IxSpec.Ring
