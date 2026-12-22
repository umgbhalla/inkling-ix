import Std

/- The prompt grid in engine/kernels/attention.metal.
   All constants here come from the dispatch and the grouped query layout [S].
   The final command emits the widths for the offline source transformation. -/

namespace PromptGrid

def original : Nat := 24
def active : Nat := 8

def key (width group : Nat) := (group / width, group % width)
def flatten (width : Nat) (job : Nat × Nat) := job.1 * width + job.2

def live (n group : Nat) := group < original * n ∧ group % original < active

/-- Every active group has a compact index with the same token and KV head.
    Expanding this index recovers exactly the original group. -/
theorem compress (n i : Nat) (h : live n i) :
    let j := flatten active (key original i)
    j < active * n ∧ key active j = key original i ∧
      flatten original (key active j) = i := by
  simp only [live, flatten, key, original, active, Prod.mk.injEq] at *
  omega

/-- Conversely no compact group is extra. The two maps are inverses. -/
theorem expand (n j : Nat) (h : j < active * n) :
    let i := flatten original (key active j)
    live n i ∧ key original i = key active j ∧
      flatten active (key original i) = j := by
  simp only [live, flatten, key, original, active, Prod.mk.injEq] at *
  omega

/-- A group still produces the same disjoint triplet of query heads. -/
theorem owner (head : Nat) (h : head < original) :
    head / 3 < active ∧ head % 3 < 3 ∧
    ∀ kv lane : Nat, lane < 3 → (3 * kv + lane = head ↔ kv = head / 3 ∧ lane = head % 3) := by
  unfold original at h
  unfold active
  refine ⟨by omega, by omega, ?_⟩
  intro kv lane hl
  omega

/-- Count a group as at most one (token, KV head) job. A duplicate or
    an idle group (e.g. token n) still costs a slot. -/
def covers (n : Nat) (jobs : List (Nat × Nat)) : Prop :=
  ∀ t k : Nat, t < n → k < active → (t, k) ∈ jobs

def compact (n : Nat) := (List.range (active * n)).map (key active)

/-- A minimum group count under this work assignment. No timing assumption. -/
theorem optimal (n : Nat) : covers n (compact n) ∧
    (compact n).length = active * n ∧
    ∀ jobs, covers n jobs → (compact n).length ≤ jobs.length := by
  refine ⟨?_, by simp [compact], ?_⟩
  · intro t k ht hk
    apply List.mem_map.mpr
    refine ⟨t * active + k, List.mem_range.mpr ?_, ?_⟩ <;>
      simp only [key, active, Prod.mk.injEq] at * <;> omega
  · intro jobs h
    have sub : List.range (active * n) ⊆ jobs.map (flatten active) := by
      intro j hj
      have bound := List.mem_range.mp hj
      apply List.mem_map.mpr
      refine ⟨(j / active, j % active), h _ _ ?_ ?_, ?_⟩ <;>
        simp only [flatten, active] at * <;> omega
    have size := List.Nodup.length_le_of_subset List.nodup_range sub
    simpa [compact] using size

/-- The original and compact group IDs fit the Metal uint at the chunk limit. -/
theorem fits (n : Nat) (h : n ≤ 256) :
    active * n ≤ original * n ∧ original * n < 2^32 := by
  unfold active original
  omega

#print axioms compress
#print axioms expand
#print axioms owner
#print axioms fits
#print axioms optimal
end PromptGrid

def main : IO Unit := IO.println s!"grid {PromptGrid.original} {PromptGrid.active}"
