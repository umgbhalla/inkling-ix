import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
/-!
# M4: the bf16 block code is lossless

A bf16 word is `sign·2^15 + exponent·2^7 + mantissa`. A block stores one exponent `top`
and a width `w`. Each weight stores `top - exponent` in `w` bits plus its eight raw
sign and mantissa bits. The packer owes two facts per block: `exponent ≤ top` and
`top - exponent < 2^w`.
-/
namespace IxSpec.BlockCode

def expo (x : ℕ) : ℕ := x / 128 % 256
def sign (x : ℕ) : ℕ := x / 32768
def mant (x : ℕ) : ℕ := x % 128

def encode (top x : ℕ) : ℕ := (top - expo x) * 256 + (sign x * 128 + mant x)

def decode (top c : ℕ) : ℕ :=
  c % 256 / 128 * 32768 + (top - c / 256) * 128 + c % 128

/-- Decoding returns the identical 16-bit word, for every word including NaN and -0. -/
theorem decode_encode (top x : ℕ) (hx : x < 65536) (h : expo x ≤ top) :
    decode top (encode top x) = x := by
  unfold decode encode expo sign mant at *
  omega

/-- A code fits in `w + 8` bits. -/
theorem encode_lt (top x w : ℕ) (hx : x < 65536) (hw : top - expo x < 2 ^ w) :
    encode top x < 2 ^ (w + 8) := by
  have hs : sign x * 128 + mant x < 256 := by unfold sign mant; omega
  have : (top - expo x + 1) * 256 ≤ 2 ^ w * 256 := Nat.mul_le_mul_right _ hw
  rw [pow_add]
  unfold encode
  norm_num
  omega

end IxSpec.BlockCode
