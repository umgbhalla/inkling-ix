import Std

/- One lane consumes a pair of adjacent vocabulary rows in each half
   tile, at two inner coordinates eight columns apart. All sizes below
   are from the Base verifier and its Metal fragment layout [S]. -/
namespace HeadWindow

def row (lane i : Nat) :=
  lane % 2 * 2 + lane / 8 % 2 * 4 + i / 2 % 2 * 8 + i % 2

def inner (lane i : Nat) :=
  lane % 8 / 2 + lane / 16 * 4 + i / 4 * 8

def owner (r k : Nat) :=
  r / 2 % 2 + k % 4 * 2 + r / 4 % 2 * 8 + k / 4 % 2 * 16

def slot (r k : Nat) :=
  r % 2 + r / 8 * 2 + k / 8 * 4

/-- Every lane's eight inputs lie in its tile and no two collide. -/
theorem distinct : ∀ (l : Fin 32) (i : Fin 8),
    row l i < 16 ∧ inner l i < 16 ∧
    owner (row l i) (inner l i) = l ∧ slot (row l i) (inner l i) = i := by
  decide +kernel

/-- Conversely, every weight in this tile belongs to a lane. -/
theorem covered : ∀ (r k : Fin 16),
    owner r k < 32 ∧ slot r k < 8 ∧
    row (owner r k) (slot r k) = r ∧ inner (owner r k) (slot r k) = k := by
  decide +kernel

def index (g b lane : Nat) := (g * (2304 / 16) + b) * 32 + lane

/-- Rounding the row prefix down to a full tile fixes the storage
    choice for the whole threadgroup. The index fits unsigned 32 bits. -/
theorem boundary (g b l tiles : Nat)
    (hg : g < 200058 / 16) (hb : b < 2304 / 16) (hl : l < 32) :
    (index g b l < 16 * tiles * (2304 / 8) ↔ g < tiles) ∧
    index g b l < 2^32 := by
  unfold index
  omega

theorem tail : (200058 / 16) * 16 = 200048 ∧ 200058 - 200048 = 10 := by decide

#print axioms distinct
#print axioms covered
#print axioms boundary
#print axioms tail
end HeadWindow
