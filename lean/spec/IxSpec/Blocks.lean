import Mathlib.Data.Nat.Basic
import Mathlib.Tactic.Ring

/-!
Global attention adds up its positions in blocks of `B`, then the blocks in order.
`value lo hi` is whatever one block computes for the positions `lo ≤ j < hi`, and `add` is any
operation. Neither has to be associative, so the statements hold for rounded addition too.
In the kernels a block sums with its own maximum and is scaled by `exp (block maximum - maximum)` when it
is joined. With one block that factor is `exp 0 = 1`, so `value` is the plain sum.
-/
namespace IxSpec.Blocks

variable {α : Type*}

/-- Number of blocks for `n` positions. -/
def count (B n : Nat) : Nat := (n + B - 1) / B

/-- The value of block `k`. -/
def part (value : Nat → Nat → α) (B n k : Nat) : α := value (k * B) (min n ((k + 1) * B))

/-- Block 0, then the others in order. -/
def total (add : α → α → α) (value : Nat → Nat → α) (B n : Nat) : α :=
  ((List.range (count B n - 1)).map fun k => part value B n (k + 1)).foldl add (part value B n 0)

/-- Up to `B` positions nothing changes: the result is the old single sum, bit for bit. -/
theorem one_block (add : α → α → α) (value : Nat → Nat → α) {B n : Nat} (h0 : 0 < n) (h : n ≤ B) :
    total add value B n = value 0 n := by
  have : count B n = 1 := by
    unfold count
    exact Nat.div_eq_of_lt_le (by omega) (by omega)
  simp [total, this, part, h]

/-- Every position is in the block `j / B`, which exists. -/
theorem covered {B n j : Nat} (hB : 0 < B) (hj : j < n) :
    j / B < count B n ∧ j / B * B ≤ j ∧ j < min n ((j / B + 1) * B) := by
  have low : j / B * B ≤ j := Nat.div_mul_le_self j B
  have high : j < (j / B + 1) * B := by
    have := Nat.lt_div_mul_add (a := j) hB
    rw [Nat.add_mul, Nat.one_mul]; exact this
  refine ⟨?_, low, lt_min hj high⟩
  unfold count
  exact (Nat.lt_div_iff_mul_lt hB).2 (by omega)

/-- No position is in two blocks. -/
theorem one_owner {B k j : Nat} (lo : k * B ≤ j) (hi : j < (k + 1) * B) : k = j / B :=
  (Nat.div_eq_of_lt_le lo hi).symm

end IxSpec.Blocks
