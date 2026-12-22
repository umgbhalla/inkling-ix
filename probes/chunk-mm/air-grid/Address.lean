import Std

/- Unsigned group IDs and packed KV addresses in Apple's intermediate
   representation. All bit widths and shifts are from the disassembly [S]. -/
namespace PromptAddress

theorem compact (g : BitVec 32) :
    (g &&& 7) = g % 8 ∧ (g >>> 3) = g / 8 := by
  constructor
  · apply BitVec.eq_of_toNat_eq
    rw [BitVec.toNat_and, BitVec.toNat_umod]
    exact Nat.and_two_pow_sub_one_eq_mod g.toNat 3
  · apply BitVec.eq_of_toNat_eq
    simp only [BitVec.toNat_ushiftRight, Nat.shiftRight_eq_div_pow, BitVec.toNat_udiv]
    rfl

theorem skip (k : BitVec 32) : (k > 7) ↔ ¬ k < 8 := by
  change (k.toNat > 7) ↔ ¬ k.toNat < 8
  omega

/-- The compact form hoists the head and lane offset out of the row loop. -/
theorem cacheIndex (row head lane : BitVec 32) :
    (((row <<< 3) + head) <<< 5) + lane = ((head <<< 5) + lane) + (row <<< 8) := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_shiftLeft, BitVec.toNat_add, Nat.shiftLeft_eq]
  omega

/-- The head shift is flagged as both signed and unsigned no-wrap. -/
theorem shiftFits (head : Nat) (h : head < 8) :
    head * 2^5 < 2^31 ∧ head * 2^5 < 2^32 := by
  omega

#print axioms compact
#print axioms skip
#print axioms cacheIndex
#print axioms shiftFits
end PromptAddress
