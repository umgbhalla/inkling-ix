import Mathlib

/-!
# The engine's sum order: a chunk step equals one-token steps

`engine/kernels/common.h` fixes one order for every weight matrix product. One-token kernels walk it in groups of 4
columns, chunk kernels in groups of 8 with Apple's matrix instruction. Here `fma`, `add` and the number type are
arbitrary, so the result holds for f32 with any rounding, for NaN and for infinities.

Assumed, measured, not proved: the matrix instruction is the left-to-right chain `run` over its 8 columns
(`probes/chunk-mm`), and the Metal compiler keeps the written order (`-fno-fast-math`).

The other theorems cover the index arithmetic of the caches, the draft undo and the expert tile table.
-/

namespace IxSpec.SumOrder

variable {F X : Type*} (fma : X → X → F → F) (add : F → F → F) (zero : F) (x w : ℕ → X)

/-- A left-to-right chain over a list of columns. -/
def run (s : F) (cols : List ℕ) : F := cols.foldl (fun s c => fma (x c) (w c) s) s

/-- Columns of chain `p` out of `P`: blocks `p, p + P, p + 2P, ...` (`n` of them), `B` ascending columns each. -/
def chainCols (P B n p : ℕ) : List ℕ :=
  (List.range n).flatMap fun j => (List.range B).map fun k => (p + j * P) * B + k

/-- The specified dot product: fold the chains in ascending order, starting at zero. -/
def dot (P B n : ℕ) : F :=
  ((List.range P).map fun p => run fma x w zero (chainCols P B n p)).foldl add zero

/-- What a kernel executes for one chain: over blocks, over `m` groups in a block, a chain over `q` columns. -/
def kernelChain (q m P n p : ℕ) (s : F) : F :=
  (List.range n).foldl (fun s j => (List.range m).foldl (fun s i =>
    run fma x w s ((List.range q).map fun k => (p + j * P) * (m * q) + i * q + k)) s) s

/-- A kernel that works in groups of `q` columns: all chains, then the final fold. -/
def kernelDot (q m P n : ℕ) : F :=
  ((List.range P).map fun p => kernelChain fma x w q m P n p zero).foldl add zero

theorem range_groups (m q : ℕ) :
    List.range (m * q) = (List.range m).flatMap fun i => (List.range q).map fun k => i * q + k := by
  induction m with
  | zero => simp
  | succ m ih => rw [Nat.succ_mul, List.range_add, ih, List.range_succ]; simp

theorem kernelChain_eq (q m P n p : ℕ) (s : F) :
    kernelChain fma x w q m P n p s = run fma x w s (chainCols P (m * q) n p) := by
  unfold kernelChain chainCols run
  rw [List.foldl_flatMap]
  congr 1
  funext s j
  rw [range_groups, List.map_flatMap, List.foldl_flatMap]
  simp [List.map_map, Function.comp_def, Nat.add_assoc]

/-- Any group size gives the specified dot product. -/
theorem kernelDot_eq (q m P n : ℕ) :
    kernelDot fma add zero x w q m P n = dot fma add zero x w P (m * q) n := by
  simp [kernelDot, dot, kernelChain_eq]

/-- Blocks of `8 h` columns: the one-token kernel (groups of 4) and the chunk kernel (groups of 8) agree. -/
theorem one_token_eq_chunk (h P n : ℕ) :
    kernelDot fma add zero x w 4 (2 * h) P n = kernelDot fma add zero x w 8 h P n := by
  rw [kernelDot_eq, kernelDot_eq]
  congr 1
  omega

/-- Draft undo. A step at `pos` writes at most 29 conv inputs into the ring of 32. An older input that a later token
`t` still reads (at most 3 back) sits in a slot the step did not touch, whatever part of the step was rejected. -/
theorem undo_keeps_history (pos i t r : ℕ) (hi : i < 29) (ht : pos ≤ t) (hr : t ≤ r + 3) (hold : r < pos) :
    (pos + i) % 32 ≠ r % 32 := by omega

/-- Local key/value ring of 1024 + 256 rows. A chunk at `pos` writes all its rows first. No row that a token `t` of
the chunk or a later one still sees (its last 1024) is overwritten. -/
theorem chunk_keeps_window (pos i t r : ℕ) (hi : i < 256) (ht : pos ≤ t) (hr : t < r + 1024) (hold : r < pos) :
    (pos + i) % 1280 ≠ r % 1280 := by omega

/-- Full expert tiles for a chunk of at most 256 tokens: 128 experts, 8 picks per token, `(users + 7) / 16` tiles each.
184 places are enough. -/
theorem full_tiles_fit (users : Fin 128 → ℕ) (h : ∑ e, users e ≤ 2048) : ∑ e, (users e + 7) / 16 ≤ 184 := by
  have h1 : 16 * ∑ e, (users e + 7) / 16 ≤ ∑ e, (users e + 7) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun e _ => Nat.mul_div_le _ _
  rw [Finset.sum_add_distrib] at h1
  simp at h1
  omega

/-- And 128 places are not: the first layout reserved 128 and could overlap (found by ix-astra). -/
theorem full_tiles_can_exceed_128 : ∃ users : Fin 128 → ℕ, ∑ e, users e = 2048 ∧ 128 < ∑ e, (users e + 7) / 16 := by
  refine ⟨fun e => if e.val < 64 then 25 else if e.val < 112 then 9 else 1, ?_, ?_⟩ <;> decide +kernel

end IxSpec.SumOrder
