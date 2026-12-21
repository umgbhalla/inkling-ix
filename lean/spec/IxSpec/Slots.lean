/-!
# S1 · visit ↦ KV-cache slot is a bijection onto Fin (12 + 12·T)

Inkling-2 has 24 physical layers; layers 6..17 (the loop core) run on every pass p < T,
the others only on pass 0. refmath.md: slot(ℓ,p) = ℓ if p = 0 else 24 + 12(p−1) + (ℓ−6).
-/
namespace IxSpec.Slots

/-- A visit (layer `l`, pass `p`) exists for pass count `T`. -/
def Valid (T l p : Nat) : Prop := l < 24 ∧ p < T ∧ (p = 0 ∨ (6 ≤ l ∧ l < 18))

/-- KV-cache slot of a visit. -/
def slot (l p : Nat) : Nat := if p = 0 then l else 24 + 12 * (p - 1) + (l - 6)

theorem slot_lt {T l p : Nat} (h : Valid T l p) : slot l p < 12 + 12 * T := by
  obtain ⟨h1, h2, h3⟩ := h
  unfold slot
  split <;> rcases h3 with h3 | ⟨h4, h5⟩ <;> omega

theorem slot_injective {T l p l' p' : Nat} (h : Valid T l p) (h' : Valid T l' p')
    (e : slot l p = slot l' p') : l = l' ∧ p = p' := by
  obtain ⟨h1, h2, h3⟩ := h
  obtain ⟨h1', h2', h3'⟩ := h'
  unfold slot at e
  split at e <;> split at e <;> rcases h3 with h3 | ⟨h4, h5⟩ <;> rcases h3' with h3' | ⟨h4', h5'⟩ <;> omega

theorem slot_surjective {T s : Nat} (hT : 1 ≤ T) (hs : s < 12 + 12 * T) :
    ∃ l p, Valid T l p ∧ slot l p = s := by
  by_cases h : s < 24
  · exact ⟨s, 0, ⟨h, by omega, Or.inl rfl⟩, by simp [slot]⟩
  · refine ⟨6 + (s - 24) % 12, (s - 24) / 12 + 1, ⟨by omega, by omega, Or.inr ⟨by omega, by omega⟩⟩, ?_⟩
    have hp : (s - 24) / 12 + 1 ≠ 0 := by omega
    unfold slot
    rw [if_neg hp]
    omega

/-- Checkpoint value: T = 3 passes gives 48 slots, matching SGLang's 48 KV layers. -/
example : 12 + 12 * 3 = 48 := rfl

end IxSpec.Slots
