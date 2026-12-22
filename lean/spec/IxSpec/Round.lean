import IxSpec.Engine
/-!
# The time of a drafting round, before anything is built

A round is: the drafter guesses, the model checks n tokens in one step, the CPU decides. This file predicts the check from byte counts
the memory speed and two fitted numbers, tests it on runs the fit has not seen, and bounds what any change can gain.

What is proved is arithmetic: IF a step costs what `check` says, up to a stated error, THEN a change gains at most this much.
Whether the Mac behaves so is measured. Times are microseconds, sizes bytes, expert counts times 10. No Mathlib.
-/
namespace IxSpec.Round
open Engine

-- ---------------------------------------------------------------- the model of a check

/-- Different experts per visit, times 10, for n neighbouring tokens. 1, 2, 4 and 8 are measured, the others lie between them on a log scale. -/
def experts : Nat → Nat
  | 1 => 80 | 2 => 125 | 3 => 164 | 4 => 192 | 5 => 223 | 6 => 248 | 7 => 270 | _ => 288

/-- Bytes of a check of n guesses and tokens, n from 2 to 8, after 150 tokens of text. From 4 tokens on the full output head is read. -/
def reads (n : Nat) : Nat := bytes ⟨n, 150, experts n, if n < 4 then Sizes.roughHead else Sizes.fullHead⟩

/-- GPU time of a check on Instruct, mean of two runs with other programs open (probes/chunk-mm/steps.swift).
A step of one token runs other kernels and is not covered: this model would be 15% too slow there. -/
def measured : List (Nat × Nat) :=
  [(2, 20476), (3, 23050), (4, 25234), (5, 28103), (6, 30409), (7, 32627), (8, 35290)]

/-- Time that no token count changes, and time per token beyond the reads: a least squares fit to `measured`. -/
def fixed : Nat := 6140
def each : Nat := 1030

def check (n : Nat) : Nat := fixed + reads n / memory + each * n

/-- a and b differ by at most p percent of b. -/
def near (p a b : Nat) : Bool := 100 * a ≤ (100 + p) * b && (100 - p) * b ≤ 100 * a

/-- Two numbers describe all seven widths within 4%. -/
theorem model_fits : measured.all (fun (n, t) => near 4 (check n) t) = true := by decide +kernel

-- ---------------------------------------------------------------- what any change can gain

/-- A finished text: tokens gained and time of every round. -/
abbrev Log := List (Nat × Nat)
def tokens (l : Log) : Nat := (l.map Prod.fst).sum
def time (l : Log) : Nat := (l.map Prod.snd).sum

/-- If no round gains more than g tokens per t microseconds, neither does the text, whatever mix of rounds it had. -/
theorem speed_cap (g t : Nat) (l : Log) (h : ∀ r ∈ l, r.1 * t ≤ g * r.2) : tokens l * t ≤ g * time l := by
  induction l with
  | nil => simp [tokens, time]
  | cons r l ih =>
    have h1 := h r (by simp)
    have h2 := ih fun q hq => h q (by simp [hq])
    simp only [tokens, time, List.map_cons, List.sum_cons, Nat.add_mul, Nat.mul_add] at *
    omega

/-- Making a part of a round free: when the part is at most p of every q microseconds of the time, at least (q - p) / q of it stays.
So the speed grows at most by q / (q - p), however good the new code is. -/
theorem part_cap (old new part p q : Nat) (hp : p ≤ q) (h : old ≤ new + part) (hs : part * q ≤ p * old) :
    (q - p) * old ≤ q * new := by
  have h1 : q * old ≤ q * new + q * part := by rw [← Nat.mul_add]; exact Nat.mul_le_mul_left q h
  have h2 : (q - p) * old + p * old = q * old := by rw [← Nat.add_mul, Nat.sub_add_cancel hp]
  have h3 : q * part = part * q := Nat.mul_comm ..
  omega

-- ---------------------------------------------------------------- runs the fit has not seen

/-- One sweep of WaveFront with perfect guesses: layers 0-5 for one token, 6-17 for three tokens on different passes, 18-23 for two
(the early exit and the real one), and two picks. It finishes one token. -/
def sweepReads : Nat :=
  let layer (l n : Nat) := Sizes.dense.getD l 0 + Sizes.expert.getD l 0 * experts n / 10
  ((List.range 6).map (layer · 1)).sum + ((List.range 12).map fun i => layer (i + 6) 3 + Sizes.controllers.getD (i + 6) 0).sum
    + ((List.range 6).map fun i => layer (i + 18) 2).sum + 2 * Sizes.roughHead
def sweep : Nat := fixed * 24 / 48 + sweepReads / memory + each * (6 + 36 + 12) / 48

/-- A round with the RedHatAI drafter that checks n / 100 tokens on average: draft, check, and 4.3% outside the GPU. -/
def drafter : Nat := 2450
def round (n : Nat) : Nat :=
  let lo := check (n / 100); let hi := check (n / 100 + 1)
  (drafter + lo + (hi - lo) * (n % 100) / 100) * 1000 / 957

/-- The sweep took 10.75 ms of GPU time: WaveFront with real readouts and perfect guesses, 127 tokens in 129 sweeps at 10.92 ms per token.
The rounds took 35.1 ms (Python code) and 33.7 ms (English reasoning). Their width, drafter time and time outside the GPU are
inputs, only the check is predicted. All of these runs are from before the split of experts with 5 to 8 users. -/
theorem predicts_other_runs : (near 6 sweep 10750 && near 5 (round 669) 35100 && near 5 (round 559) 33700) = true := by
  decide +kernel

/-- If a sweep takes at least 90% of the prediction, WaveFront stays below 105 tokens per second even when every guess is right. -/
theorem wavefront_cap (l : Log) (h1 : ∀ r ∈ l, r.1 ≤ 1) (h2 : ∀ r ∈ l, 9 * sweep ≤ 10 * r.2) :
    tokens l * 1000000 ≤ 105 * time l := by
  have hs : 1000000 * 10 ≤ 105 * (9 * sweep) := by decide +kernel
  have := speed_cap 105 1000000 l fun r hr => by have := h1 r hr; have := h2 r hr; omega
  omega

-- ---------------------------------------------------------------- ideas for the round of 35.1 ms, most each could gain

/-- (name, microseconds that disappear if the idea works perfectly). The third is built: it gave 2%. Its 2.8 ms are an estimate:
the 8.4 ms the wide kernel took alone in a check of 8 tokens, less 5.6 ms for twice as many narrow jobs. -/
def ideas : List (String × Nat) :=
  [("no time per token beyond the reads", each * 669 / 100), ("no fixed cost in a check", fixed),
   ("two narrow jobs for experts with 5 to 8 users", 2800), ("free drafter", drafter), ("nothing outside the GPU", 1509),
   ("5-bit output head in checks", (Sizes.fullHead - Sizes.roughHead) / memory), ("12-bit dense weights in checks", 513600000 / memory)]

/-- None of them alone gives a quarter more speed, and all but the first two stay below 9%. -/
theorem idea_caps : (ideas.all (fun i => i.2 * 5 ≤ 35100) && (ideas.drop 2).all (fun i => i.2 * 109 ≤ 9 * 35100)) = true := by
  decide +kernel

/-- Prints the model next to the measurements: `#eval IxSpec.Round.table`. -/
def table : IO Unit := do
  let ms (us : Nat) := toString (us / 1000) ++ "." ++ toString (us % 1000 / 100)
  IO.println "tokens  GB  reads  fixed  per token  predicted  measured"
  for (n, t) in measured do
    IO.println s!"{n}\t{ms (reads n / 1000000)}\t{ms (reads n / memory)}\t{ms fixed}\t{ms (each * n)}\t{ms (check n)}\t{ms t}"
  IO.println s!"WaveFront sweep {ms sweep}, measured 10.7. Rounds {ms (round 669)} and {ms (round 559)}, measured 35.1 and 33.7"
  for (name, us) in ideas do IO.println s!"{name}: at most +{100 * us / (35100 - us)}%"

end IxSpec.Round
