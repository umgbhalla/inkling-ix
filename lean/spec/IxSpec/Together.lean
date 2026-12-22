import Mathlib.Logic.Function.Iterate

/-!
Several texts in one engine. A step serves some of the texts and leaves the rest alone.
Each text ends where it would have ended by itself, whatever the schedule was: texts may
join late, pause, or stop early.

The hypothesis is built into `step`: the new state of a text is a function of its own state.
The engine must earn that (separate caches, conv inputs and tokens per lane; batched kernels
whose output for one row does not depend on the other rows). The gate checks it by bytes.
-/
namespace IxSpec.Together

variable {L S : Type*} [DecidableEq L]

/-- One step for the texts in `who`. -/
def step (f : S → S) (who : List L) (s : L → S) : L → S :=
  fun l => if l ∈ who then f (s l) else s l

/-- How many steps of a schedule serve text `l`. -/
def turns (l : L) (plan : List (List L)) : Nat := (plan.filter (l ∈ ·)).length

/-- Running a schedule gives every text exactly its own run, as long as its number of turns. -/
theorem together_eq_alone (f : S → S) (plan : List (List L)) (s : L → S) (l : L) :
    (plan.foldl (fun s who => step f who s) s) l = f^[turns l plan] (s l) := by
  induction plan generalizing s with
  | nil => rfl
  | cons who rest ih =>
    rw [List.foldl_cons, ih]
    by_cases h : l ∈ who
    · simp [turns, step, h, Function.iterate_succ_apply]
    · simp [turns, step, h]

/-- Two schedules that serve a text equally often give it the same result. -/
theorem schedule_free (f : S → S) (p q : List (List L)) (s : L → S) (l : L)
    (h : turns l p = turns l q) :
    (p.foldl (fun s who => step f who s) s) l = (q.foldl (fun s who => step f who s) s) l := by
  rw [together_eq_alone, together_eq_alone, h]

end IxSpec.Together
