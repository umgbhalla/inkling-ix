import IxSpec.Sizes
/-!
# The engine and the Mac, as numbers

The network side: which weights a step must read and how much it must multiply.
The Mac side: how fast memory and the matrix units can go. These are measured limits, not proved ones.
Together they give a floor for the time of a step, whatever kernels are used and however work is split over GPU, CPU and NPU.

No Mathlib here, so this file checks in seconds. `lean --run` prints the table.
-/
namespace IxSpec.Engine

-- ---------------------------------------------------------------- the network

structure Visit where
  layer : Nat
  pass : Nat

/-- Layers 6 to 17 run three times. -/
def visits : List Visit :=
  (List.range 6).map (⟨·, 0⟩) ++ (List.range 3).flatMap (fun p => (List.range 12).map (⟨· + 6, p⟩)) ++ (List.range 6).map (⟨· + 18, 0⟩)

theorem visit_count : visits.length = 48 := by decide

def isGlobal (v : Visit) : Bool := v.layer % 6 == 5
theorem global_count : (visits.filter isGlobal).length = 8 := by decide

/-- What a step is asked to do. `experts` is the number of different experts per visit, times 10. -/
structure Step where
  tokens : Nat
  context : Nat
  experts : Nat
  head : Nat

def rowBytes : Nat := 8 * 128 * 2 * 2          -- keys and values of one position: 8 heads, 128 wide, 16 bit

def denseBytes : Nat :=
  (visits.map fun v => Sizes.dense.getD v.layer 0 + if v.pass = 0 then 0 else Sizes.controllers.getD v.layer 0).sum
def expertBytes (s : Step) : Nat := (visits.map fun v => Sizes.expert.getD v.layer 0).sum * s.experts / 10
/-- Local layers look back at most 1,024 positions, global layers at everything. The tokens of a step can share one read. -/
def cacheBytes (s : Step) : Nat := (40 * min s.context 1024 + 8 * s.context) * rowBytes

/-- Bytes a step reads. Weights are read once for all its tokens.
This is a model of a step, not a fact about the hardware: it assumes that no weights stay in the chip cache from the step before,
and it uses the average number of experts for 4-bit and 8-bit layers alike. -/
def bytes (s : Step) : Nat := denseBytes + expertBytes s + cacheBytes s + s.head

/-- Multiply-adds of a step in the matrix products. Attention scores are not counted, and the few weights of norms are. Every token uses 8 experts of 7,962,624 weights in each visit. -/
def products (s : Step) : Nat := s.tokens * (denseBytes / 2 + 48 * 8 * 7962624)

-- ---------------------------------------------------------------- the Mac

/-- Bytes and operations per microsecond. GPU alone reads 510 GB/s, GPU and NPU together 492. Matrix units 15.6 TFLOPS. -/
def memory : Nat := 510000
def compute : Nat := 15600000
/-- The best rate measured so far with our mix of fp32 inputs and BF16 weights. Not a limit, only a more honest target. -/
def reached : Nat := 10440000

/-- One run of a step: what each unit (GPU, CPU, NPU) read. They share one memory, so the limit holds for their sum. -/
structure Run where
  read : List Nat
  time : Nat          -- microseconds
  shared : read.sum ≤ memory * time

-- ---------------------------------------------------------------- floors

/-- A step that has to read `need` bytes takes at least need / memory, however the reads are split over the units. -/
theorem memory_floor (r : Run) (need : Nat) (h : need ≤ r.read.sum) : need / memory ≤ r.time := by
  have := Nat.le_trans h r.shared
  exact Nat.div_le_of_le_mul this

def one : Step := ⟨1, 0, 80, Sizes.roughHead⟩

/-- If a step reads all its weights from memory (`h`), one token at a time with an empty cache stays below 105 tokens per second,
with any mix of GPU, CPU and NPU. `h` and `Run.shared` are assumptions about this Mac. -/
theorem one_token_cap (r : Run) (h : bytes one ≤ r.read.sum) : 1000000 < 105 * r.time := by
  have h1 := Nat.le_trans h r.shared
  have h2 : bytes one = 4887639336 := by decide +kernel
  rw [h2] at h1
  unfold memory at h1
  omega

end IxSpec.Engine

open IxSpec IxSpec.Engine in
def main : IO Unit := do
  let ms (us : Nat) := toString (us / 1000) ++ "." ++ toString (us % 1000 / 100)
  IO.println "tokens  experts   MB   memory ms   compute ms   tokens/s at most   at the best measured rate"
  for (n, ctx, e, h) in [(1, 1024, 80, Sizes.roughHead), (8, 1024, 288, Sizes.fullHead), (8, 1024, 516, Sizes.fullHead),
                         (32, 1024, 1118, 0), (128, 1024, 1280, 0), (256, 1024, 1280, 0), (512, 1024, 1280, 0)] do
    let s : Step := ⟨n, ctx, e, h⟩
    let m := bytes s / memory; let c := 2 * products s / compute; let t := max m c; let r := max m (2 * products s / reached)
    IO.println s!"{n}\t{e / 10}\t{bytes s / 1000000}\t{ms m}\t{ms c}\t{n * 1000000 / t}\t{n * 1000000 / r}"
