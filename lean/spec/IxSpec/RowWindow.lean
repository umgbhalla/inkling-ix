import Std.Tactic.BVDecide

/-! 12-bit packing of dense weights. A row is packed when its exponents span at most 16 values. Then a 16-bit word minus
the row's smallest exponent fits in 12 bits. Every such word comes back unchanged.
Names follow packing.h (encode) and whole.metal (decode). -/

namespace IxSpec.RowWindow

abbrev W := BitVec 16

/-- Sign to bit 0, magnitude minus base above it. -/
def code (word base : W) : W := (((word &&& 0x7fff) - base) <<< 1) ||| (word >>> 15)
def restore (c base : W) : W := (c &&& 0xfff).rotateLeft 15 + base

/-- The row test: the exponent of the word is at most 15 above the base, whose low 7 bits are 0. -/
def Fits (word base : W) : Prop :=
  base &&& 0x807f = 0 ∧ base ≤ word &&& 0x7fff ∧ ((word &&& 0x7f80) - base) >>> 7 ≤ 15

theorem code_lt (word base : W) (h : Fits word base) : code word base ≤ 0xfff := by
  simp only [Fits, code] at *; bv_decide

theorem restore_code (word base : W) (h : Fits word base) : restore (code word base) base = word := by
  simp only [Fits, code, restore] at *; bv_decide

/-- Three stored words hold four codes. The fourth is split over the high nibbles. -/
def packA (p d : W) : W := p ||| (d <<< 12)
def packB (p d : W) : W := p ||| ((d &&& 0xf0) <<< 8)
def packC (p d : W) : W := p ||| ((d &&& 0xf00) <<< 4)
def fourth (a b c : W) : W := (a >>> 12) ||| ((b >>> 8) &&& 0xf0) ||| ((c >>> 4) &&& 0xf00)

/-- **No loss.** Four weights of a packed row, stored in three words, all come back bit for bit. -/
theorem block_round_trip (p q r s base : W) (hp : Fits p base) (hq : Fits q base) (hr : Fits r base) (hs : Fits s base) :
    let a := packA (code p base) (code s base)
    let b := packB (code q base) (code s base)
    let c := packC (code r base) (code s base)
    restore a base = p ∧ restore b base = q ∧ restore c base = r ∧ restore (fourth a b c) base = s := by
  simp only [Fits, code, restore, packA, packB, packC, fourth] at *
  refine ⟨?_, ?_, ?_, ?_⟩ <;> bv_decide

end IxSpec.RowWindow
