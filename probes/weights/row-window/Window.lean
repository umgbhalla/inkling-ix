import Std

/- All format widths and limits below are from the row-window format [S].
   A BF16 word is sign * 32768 + exponent * 128 + mantissa. -/
namespace RowWindow

def code (sign exponent mantissa base : Nat) : Nat :=
  2 * ((exponent - base) * 128 + mantissa) + sign

def restore (value base : Nat) : Nat :=
  value % 2 * 32768 + value / 2 + base * 128

theorem roundTrip (s e m b : Nat) (hs : s < 2) (he : e < 256) (hm : m < 128)
    (lo : b ≤ e) (hi : e ≤ b + 15) :
    code s e m b < 4096 ∧
    restore (code s e m b) b = s * 32768 + e * 128 + m ∧
    restore (code s e m b) b < 65536 := by
  unfold restore code
  omega

/-- The shader masks each packed word then rotates left in a 16-bit
    register to move the sign to its BF16 position. -/
theorem rotation (word : BitVec 16) :
    ((word &&& 4095).rotateLeft 15).toNat =
      word.toNat % 4096 % 2 * 32768 + (word.toNat % 4096) / 2 := by
  rw [BitVec.toNat_rotateLeft_eq_add, BitVec.toNat_and]
  have mask : word.toNat &&& (4095 : BitVec 16).toNat = word.toNat % 4096 := by
    exact Nat.and_two_pow_sub_one_eq_mod word.toNat 12
  rw [mask]
  change ((word.toNat % 4096) * 32768 + (word.toNat % 4096) / 2) % 65536 = _
  omega

/-- The high nibble in each stored word belongs to the fourth code. -/
def pack (a b c d : Nat) : Nat × Nat × Nat :=
  (a + (d % 16) * 4096, b + (d / 16 % 16) * 4096, c + (d / 256) * 4096)

def unpack (p : Nat × Nat × Nat) : Nat × Nat × Nat × Nat :=
  let (x, y, z) := p
  (x % 4096, y % 4096, z % 4096, x / 4096 + (y / 4096) * 16 + (z / 4096) * 256)

theorem nibbles (a b c d : Nat) (ha : a < 4096) (hb : b < 4096)
    (hc : c < 4096) (hd : d < 4096) :
    unpack (pack a b c d) = (a, b, c, d) ∧
    (pack a b c d).1 < 65536 ∧ (pack a b c d).2.1 < 65536 ∧
    (pack a b c d).2.2 < 65536 := by
  simp only [pack, unpack, Prod.mk.injEq]
  omega

/-- A SIMD group computes a pair of rows. Both choose the same format. -/
theorem uniform (group pairs : Nat) :
    (2 * group < 2 * pairs) ↔ (2 * group + 1 < 2 * pairs) := by
  omega

#print axioms roundTrip
#print axioms rotation
#print axioms nibbles
#print axioms uniform

end RowWindow
