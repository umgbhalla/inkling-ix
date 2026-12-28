import Mathlib.Basic.Real.Basic
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic
import IxSpec.Ring

/-!
# The engine's sum order: a chunk step equals one-token steps

`engine/kernels/common.h` fixes one order for every weight matrix product. One-token kernels walk it in groups of 4
columns, chunk kernels in groups of 8 with Apple's matrix instruction. Here `fma`, `add` and the number type are
arbitrary, so nothing about rounding is assumed. One thing is needed for experts: `expert_tile` hands the matrix
instruction (weight, input) where the one-token kernel uses (input, weight), so `fma` must not care about the order of
its two factors. IEEE f32 does not, up to the payload bits of a NaN. Dense kernels need no such hypothesis.

Assumed, measured, not proved: the matrix instruction is the left-to-right chain `run` over its 8 columns
(`probes/chunk-mm`), the Metal compiler keeps the written order (`-fno-fast-math`), and both kernels decode the same
weights and inputs. The loops below are copied from the kernels by hand.

| Kernel | P | block | n for each width |
|---|---|---|---|
| dense (gemv, wo_conv, gemm) | 16 | 16 | 9, 12, 18 for 2304, 3072, 4608 |
| NVFP4 experts | 8 | 8 | 36, 18 for 2304, 1152 |
| MXFP8 experts | 8 | 16 | 18, 9 for 2304, 1152 |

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

/-- The same for experts, where the chunk kernel swaps the two factors. -/
theorem expert_token_eq_tile (hswap : ∀ a b s, fma a b s = fma b a s) (P B n q m : ℕ) (hB : m * q = B) :
    kernelDot fma add zero w x q m P n = dot fma add zero x w P B n := by
  subst hB
  rw [kernelDot_eq]
  have h : ∀ (s : F) (cols : List ℕ), run fma w x s cols = run fma x w s cols := by
    intro s cols
    unfold run
    congr 1
    funext s c
    exact hswap _ _ _
  simp [dot, h]

/-- The swap hypothesis is needed (counterexample by ix-astra): an `fma` that returns its first factor. -/
theorem swap_is_needed : ∃ (fma : ℕ → ℕ → ℕ → ℕ) (add : ℕ → ℕ → ℕ) (x w : ℕ → ℕ),
    kernelDot fma add 0 w x 1 1 1 1 ≠ kernelDot fma add 0 x w 1 1 1 1 :=
  ⟨fun a _ _ => a, fun _ b => b, fun _ => 1, fun _ => 2, by decide⟩

/-- Draft undo. A step at `pos` writes the conv inputs of at most 29 positions into the ring of 32. Take any position
`r` that a later read needs: before the step, or kept from it. No other position of the step shares its slot, so
rejected guesses overwrite nothing that is still read (reads go at most 3 back from a token `t ≥ pos`). -/
theorem undo_keeps_history (pos i t r : ℕ) (hi : i < 29) (ht : pos ≤ t) (hr : t ≤ r + 3) (hin : r < pos + 29)
    (hne : pos + i ≠ r) : (pos + i) % 32 ≠ r % 32 := by omega

/-- The first three tokens read positions before the text. The kernel computes them in u32, which lands on slots
that no step at `pos ≤ t` has written, so they still hold the initial zero. -/
theorem cold_start_reads_zero (pos i t lag : ℕ) (hi : i < 29) (ht : pos ≤ t) (hlag : t < lag) (h3 : lag ≤ 3) :
    ((t + 2 ^ 32 - lag) % 2 ^ 32) % 32 ≠ (pos + i) % 32 := by omega

/-- A chunk at `pos` writes all its rows first. No write can replace a different row `r` still visible
to a query `t` in the chunk if the ring holds the window and the chunk. -/
theorem chunk_keeps_window_of_size (window chunk pos i t r : ℕ) (hi : i < chunk) (ht : pos ≤ t)
    (hr : t < r + window) (hin : r < pos + chunk) (hne : pos + i ≠ r) :
    (pos + i) % (window + chunk) ≠ r % (window + chunk) := by
  intro heq
  rcases le_total (pos + i) r with h | h
  · exact hne (Ring.ring_distinct h (by omega) heq)
  · exact hne (Ring.ring_distinct h (by omega) heq.symm).symm

/-- The local key and value ring holds 1024 window rows and 512 prompt rows [S]. -/
theorem chunk_keeps_window (pos i t r : ℕ) (hi : i < 512) (ht : pos ≤ t) (hr : t < r + 1024) (hin : r < pos + 512)
    (hne : pos + i ≠ r) : (pos + i) % 1536 ≠ r % 1536 :=
  chunk_keeps_window_of_size 1024 512 pos i t r hi ht hr hin hne

/-- A chunk of 512 tokens has at most 4096 picks across 128 experts [S]. Each expert needs
`(users + 7) / 16` wide tiles, including any last tile with 9 to 15 users [S]. -/
theorem full_tiles_fit (users : Fin 128 → ℕ) (h : ∑ e, users e ≤ 4096) : ∑ e, (users e + 7) / 16 ≤ 312 := by
  have h1 : 16 * ∑ e, (users e + 7) / 16 ≤ ∑ e, (users e + 7) := by
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum fun e _ => Nat.mul_div_le _ _
  rw [Finset.sum_add_distrib] at h1
  simp at h1
  omega

/-- And 128 places are not: the first layout reserved 128 and could overlap (found by ix-astra). -/
theorem full_tiles_can_exceed_128 : ∃ users : Fin 128 → ℕ, ∑ e, users e = 2048 ∧ 128 < ∑ e, (users e + 7) / 16 := by
  refine ⟨fun e => if e.val < 64 then 25 else if e.val < 112 then 9 else 1, ?_, ?_⟩ <;> decide +kernel

/-! ## The 32-row expert kernel (ix-astra's rowpair, split chains)

Each of 8 SIMD groups walks one chain, so `expert_token_eq_tile` covers its sum order. The groups then share the final
sums: group `p` takes matrix `i` of the rows and `j` of the users, and a lane holds two results of it. -/

/-- Row and user that SIMD group `p`, lane `l`, element `n` writes, for `m` groups of 8 users. -/
def writes (m : ℕ) (t : Fin 8 × Fin 32 × Fin 2) : ℕ × ℕ :=
  let (p, l, n) := t
  (p / m * 8 + (l % 8 / 2 + l / 16 * 4), p % m * 8 + (l % 2 * 2 + l / 8 % 2 * 4) + n)

/-- The writer of a row and user. -/
def writer (m : ℕ) (o : ℕ × ℕ) : Fin 8 × Fin 32 × Fin 2 :=
  (Fin.ofNat 8 (o.1 / 8 * m + o.2 / 8),
   Fin.ofNat 32 (o.1 % 8 / 4 * 16 + o.2 % 8 / 4 * 8 + o.1 % 4 * 2 + o.2 % 4 / 2), Fin.ofNat 2 o.2)

/-- **One writer each.** 32 rows by 16 users: no result is written twice, and none is left out. -/
theorem one_writer_16 : (∀ t, writer 2 (writes 2 t) = t) ∧ ∀ r < 32, ∀ u < 16, writes 2 (writer 2 (r, u)) = (r, u) := by
  constructor <;> decide +kernel

/-- With 8 users only 4 of the 8 groups are needed. The others stop. -/
theorem one_writer_8 : (∀ t, writer 1 (writes 1 t) = t) ∧
    ∀ r < 32, ∀ u < 8, (writer 1 (r, u)).1 < 4 ∧ writes 1 (writer 1 (r, u)) = (r, u) := by
  constructor <;> decide +kernel

end IxSpec.SumOrder
