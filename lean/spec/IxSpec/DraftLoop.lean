import IxSpec.NoLoss

/-!
# The decode loop with its real memory

`NoLoss.spec_bit_identical` treats the model as a pure function of the text. The engine is a machine: every token
writes one row into each cache, caches are rings, and rejected guesses leave wrong rows behind. Here the machine is
modelled with that garbage, and the loop of `engine/main.swift` is shown to print exactly the tokens of plain decoding,
for any drafter, any draft length and any mix of drafting, copying and pausing.

Assumed, not proved here:
* A step over several tokens gives the picks, and the rows that are still read, of the same tokens one at a time.
  Tested bit for bit; the matrix part is in SumOrder. (Prompt chunks keep only the last 4 conv inputs, which is enough.)
* `reads`: position `t` looks only at rows of positions before `t` that lie in the window.
* The step is a function of memory and token ids: the GPU repeats itself, steps run in the order they were committed, and
  nobody changes the token ids of a step before it has read them. The host once broke the last
  point (found by ix-astra). Now every step owns the storage of its ids, see engine/tests/prompt_ids.swift.

How the engine fits in:
* The first three tokens read conv inputs from before the text, which are zero. Take three padding positions in front
  whose rows are zero. The engine's zeroed buffers are the memory after them. So position `t` of the text is `t + 3`
  here, and its conv slot `t % 32` is `(t + 3 + 29) % 32`.
* Global caches are read without limit. Their `window` is the context limit, 524,288.
* The step that ends the prompt is a drafting step with no guesses. The program cuts the text at the length asked for.
-/

namespace IxSpec.DraftLoop

/-- `S`: caches (keys, values and conv inputs of every visit). `A`: addresses. `E`: rows. `τ`: tokens. -/
structure Machine (S A E τ : Type*) where
  /-- How many positions back a cache is read. -/
  window : S → ℕ
  /-- Where the row of a position is stored. -/
  slot : S → ℕ → A
  /-- The rows position `t` writes, from the rows it can see and its token. -/
  row : (S → ℕ → E) → ℕ → τ → S → E
  /-- The greedy pick after position `t`. -/
  pick : (S → ℕ → E) → ℕ → τ → τ
  reads : ∀ v v' t x, (∀ s r, r < t → t ≤ r + window s → v s r = v' s r) →
    row v t x = row v' t x ∧ pick v t x = pick v' t x

variable {S A E τ : Type*} [DecidableEq A] [DecidableEq τ] (M : Machine S A E τ)

/-- Rows seen through the memory. -/
def view (m : S → A → E) : S → ℕ → E := fun s r => m s (M.slot s r)

/-- One token through the engine: overwrite its slot in every cache. -/
def write (m : S → A → E) (t : ℕ) (x : τ) : S → A → E :=
  fun s a => if a = M.slot s t then M.row (view M m) t x s else m s a

/-- A step over several tokens from position `t`: the memory after it and the pick after each token. -/
def feed (m : S → A → E) (t : ℕ) : List τ → (S → A → E) × List τ
  | [] => (m, [])
  | x :: xs => ((feed (write M m t x) (t + 1) xs).1, M.pick (view M m) t x :: (feed (write M m t x) (t + 1) xs).2)

/-- `check` in main.swift: append the first pick, then go on while the guess equals the pick before it. -/
def accept : List τ → List τ → List τ
  | _, [] => []
  | [], p :: _ => [p]
  | g :: gs, p :: ps => p :: if g = p then accept gs ps else []

/-! ## The ideal: memory without reuse, no guesses -/

def idealFrom (v : S → ℕ → E) (t : ℕ) : List τ → S → ℕ → E
  | [] => v
  | x :: xs => idealFrom (fun s r => if r = t then M.row v t x s else v s r) (t + 1) xs

/-- The rows of a text, every position in its own place. `e` fills the rest and is never read. -/
def ideal (e : E) (b : List τ) : S → ℕ → E := idealFrom M (fun _ _ => e) 0 b

omit [DecidableEq A] [DecidableEq τ] in
theorem idealFrom_concat (v : S → ℕ → E) (t : ℕ) (b : List τ) (x : τ) :
    idealFrom M v t (b ++ [x]) =
      fun s r => if r = t + b.length then M.row (idealFrom M v t b) (t + b.length) x s else idealFrom M v t b s r := by
  induction b generalizing v t with
  | nil => simp [idealFrom]
  | cons y b ih => simp only [List.cons_append, idealFrom, ih, List.length_cons, Nat.add_assoc, Nat.add_comm 1]

omit [DecidableEq A] [DecidableEq τ] in
theorem ideal_concat (e : E) (b : List τ) (x : τ) :
    ideal M e (b ++ [x]) = fun s r => if r = b.length then M.row (ideal M e b) b.length x s else ideal M e b s r := by
  simpa [ideal] using idealFrom_concat M (fun _ _ => e) 0 b x

/-- Plain decoding: the token after a text. The last token of the text has not been run yet. -/
def next (e : E) (x₀ : τ) (c : List τ) : τ := M.pick (ideal M e c.dropLast) c.dropLast.length (c.getLastD x₀)

/-! ## The invariant -/

/-- The memory holds the right row for every position before `b.length` that position `b.length` or a later one reads.
Nothing is said about other addresses: they may hold leftovers of rejected guesses. -/
def Good (e : E) (m : S → A → E) (b : List τ) : Prop :=
  ∀ s r, r < b.length → b.length ≤ r + M.window s → m s (M.slot s r) = ideal M e b s r

/-- Rings are large enough: a step of at most `K` tokens never lands on a row that is still read. -/
def Roomy (K : ℕ) : Prop := ∀ s r q, r < q → q < r + M.window s + K → M.slot s q ≠ M.slot s r

omit [DecidableEq A] [DecidableEq τ] in
theorem good_reads {e : E} {m : S → A → E} {b : List τ} (h : Good M e m b) (x : τ) :
    M.row (view M m) b.length x = M.row (ideal M e b) b.length x ∧
      M.pick (view M m) b.length x = M.pick (ideal M e b) b.length x :=
  M.reads _ _ _ _ fun s r hr hw => h s r hr hw

omit [DecidableEq τ] in
/-- Running the next token of the text keeps the invariant. Also covers reading the prompt. -/
theorem good_write {K : ℕ} (hK : 1 ≤ K) (room : Roomy M K) {e : E} {m : S → A → E} {b : List τ}
    (h : Good M e m b) (x : τ) : Good M e (write M m b.length x) (b ++ [x]) := by
  intro s r hr hw
  rw [List.length_append, List.length_singleton] at hr hw
  rw [ideal_concat]
  by_cases hrb : r = b.length
  · subst hrb
    simp [write, (good_reads M h x).1]
  · have hlt : r < b.length := by omega
    have hne : M.slot s r ≠ M.slot s b.length := (room s r b.length hlt (by omega)).symm
    simp only [write, hne, hrb, ite_false]
    exact h s r hlt (by omega)

omit [DecidableEq τ] in
/-- A step changes only the slots of its own positions. -/
theorem feed_elsewhere (xs : List τ) (m : S → A → E) (t : ℕ) (s : S) (a : A)
    (h : ∀ i, i < xs.length → M.slot s (t + i) ≠ a) : (feed M m t xs).1 s a = m s a := by
  induction xs generalizing m t with
  | nil => rfl
  | cons x xs ih =>
    rw [feed, ih]
    · have h0 : a ≠ M.slot s t := fun ha => h 0 (by simp) (by simpa using ha.symm)
      simp [write, h0]
    · intro i hi
      have := h (i + 1) (by simpa using hi)
      rwa [show t + 1 + i = t + (i + 1) by omega]

/-- One drafting step on the real memory gives the text of `NoLoss.verify`, and leaves a good memory, although rows of
rejected guesses stay in it. -/
theorem step_correct {K : ℕ} (room : Roomy M K) (e : E) (x₀ : τ) (gs : List τ) (m : S → A → E) (b : List τ) (x : τ)
    (hlen : gs.length + 1 ≤ K) (h : Good M e m b) :
    (b ++ [x]) ++ accept gs (feed M m b.length (x :: gs)).2 = NoLoss.verify (next M e x₀) gs (b ++ [x]) ∧
      Good M e (feed M m b.length (x :: gs)).1 (NoLoss.verify (next M e x₀) gs (b ++ [x])).dropLast := by
  have hp : M.pick (view M m) b.length x = next M e x₀ (b ++ [x]) := by
    simp [next, (good_reads M h x).2]
  have h1 : Good M e (write M m b.length x) (b ++ [x]) := good_write M (by omega) room h x
  induction gs generalizing m b x with
  | nil =>
    refine ⟨by simp [feed, accept, NoLoss.verify, hp], ?_⟩
    simpa [feed, NoLoss.verify] using h1
  | cons g gs ih =>
    by_cases hg : g = next M e x₀ (b ++ [x])
    · have hlen' : gs.length + 1 ≤ K := by simp only [List.length_cons] at hlen; omega
      have hp1 : M.pick (view M (write M m b.length x)) (b ++ [x]).length g = next M e x₀ ((b ++ [x]) ++ [g]) := by
        have := (good_reads M h1 g).2
        simpa [next] using this
      obtain ⟨t1, t2⟩ := ih (write M m b.length x) (b ++ [x]) g hlen' h1 hp1 (good_write M (by omega) room h1 g)
      rw [List.length_append, List.length_singleton] at t1 t2
      rw [NoLoss.verify, ite_eq_left hg]
      refine ⟨?_, ?_⟩
      · rw [← t1]
        conv_lhs => rw [feed]
        simp only [accept, hp, ite_eq_left hg]
        rw [← hg]
        simp
      · rw [feed]
        exact t2
    · rw [NoLoss.verify, ite_eq_right hg]
      refine ⟨by rw [feed]; simp [accept, hp, hg], ?_⟩
      rw [List.dropLast_concat, feed]
      intro s r hr hw
      rw [feed_elsewhere]
      · exact h1 s r hr hw
      · intro i hi
        rw [List.length_append, List.length_singleton] at hr hw
        simp only [List.length_cons] at hlen hi
        exact room s r _ (by omega) (by omega)

/-! ## The whole loop -/

/-- The loop: a drafter sees memory and text (so it may be a copy, a neural net, a clock, or nothing) and proposes any
guesses. They are cut to `K - 1`. -/
def loop (K : ℕ) (drafter : (S → A → E) → List τ → List τ) : ℕ → (S → A → E) → List τ → List τ → List τ
  | 0, _, b, new => b ++ new
  | n + 1, m, b, new =>
    match new with
    | [] => b
    | x :: _ =>
      let gs := (drafter m (b ++ [x])).take (K - 1)
      let r := feed M m b.length (x :: gs)
      let c := (b ++ [x]) ++ accept gs r.2
      loop K drafter n r.1 c.dropLast (c.getLast?.toList)

/-- **No loss.** Whatever the drafter does, `n` steps print exactly the tokens of plain decoding, at least `n` of them. -/
theorem loop_eq_plain {K : ℕ} (hK : 1 ≤ K) (room : Roomy M K) (e : E) (x₀ : τ)
    (drafter : (S → A → E) → List τ → List τ) (n : ℕ) (m : S → A → E) (b : List τ) (x : τ) (h : Good M e m b) :
    ∃ k, n ≤ k ∧ loop M K drafter n m b [x] = NoLoss.gen (next M e x₀) k (b ++ [x]) := by
  induction n generalizing m b x with
  | zero => exact ⟨0, le_rfl, rfl⟩
  | succ n ih =>
    simp only [loop]
    set gs := (drafter m (b ++ [x])).take (K - 1) with hgs
    have hlen : gs.length + 1 ≤ K := by
      have : gs.length ≤ K - 1 := by rw [hgs]; exact List.length_take_le _ _
      omega
    obtain ⟨t1, t2⟩ := step_correct M room e x₀ gs m b x hlen h
    rw [t1]
    obtain ⟨a, ha, hv⟩ := NoLoss.verify_eq_gen (next M e x₀) gs (b ++ [x])
    set c := NoLoss.verify (next M e x₀) gs (b ++ [x]) with hc
    have hne : c ≠ [] := by
      intro h0
      have := congrArg List.length t1
      rw [h0] at this
      simp at this
    have hlast : c.getLast?.toList = [c.getLast hne] := by rw [List.getLast?_eq_some_getLast hne]; rfl
    rw [hlast]
    obtain ⟨k, hk, hr⟩ := ih (feed M m b.length (x :: gs)).1 c.dropLast (c.getLast hne) t2
    refine ⟨a + k, by omega, ?_⟩
    rw [hr, List.dropLast_append_getLast hne, hv, NoLoss.gen_add]

omit [DecidableEq A] [DecidableEq τ] in
/-- Before the first token any memory is good. -/
theorem good_start (e : E) (m : S → A → E) : Good M e m [] := by
  intro s r hr
  simp at hr

omit [DecidableEq τ] in
/-- Reading a prompt from any memory leaves a good one. -/
theorem good_prompt {K : ℕ} (hK : 1 ≤ K) (room : Roomy M K) (e : E) (p : List τ) (m : S → A → E) (b : List τ)
    (h : Good M e m b) : Good M e (feed M m b.length p).1 (b ++ p) := by
  induction p generalizing m b with
  | nil => simpa [feed] using h
  | cons x p ih =>
    have := ih (write M m b.length x) (b ++ [x]) (good_write M hK room h x)
    simpa [feed] using this

/-! ## The engine's sizes (KVLayout in Engine.swift) -/

/-- Conv inputs: read 3 back, ring of 32, steps of at most 29 tokens. `c` shifts the positions. -/
theorem conv_ring_roomy (c r q : ℕ) (h : r < q) (hq : q < r + 3 + 29) : (q + c) % 32 ≠ (r + c) % 32 := by omega
/-- The local ring holds 1536 rows [S]. A step looks back 1023 rows and writes up to 512 prompt rows
or 29 rows when checking guesses [S]. -/
theorem local_ring_roomy (c r q : ℕ) (h : r < q) (hq : q < r + 1023 + 512) : (q + c) % 1536 ≠ (r + c) % 1536 := by omega

/-- The three kinds of cache in the engine: conv inputs, local keys and values, and global ones with a row for each
position. -/
def EngineCache (M : Machine S ℕ E τ) (s : S) : Prop :=
  (M.window s = 3 ∧ ∃ c, ∀ t, M.slot s t = (t + c) % 32) ∨ (M.window s = 1023 ∧ ∃ c, ∀ t, M.slot s t = (t + c) % 1536) ∨
    Function.Injective (M.slot s)

/-- **The engine's drafting loses nothing**, given the assumptions at the top: read a prompt `p ++ [x]` (padding
included), then run `n` steps of at most 29 tokens with any drafter. The text is that of plain decoding. -/
theorem engine_eq_plain (M : Machine S ℕ E τ) (sizes : ∀ s, EngineCache M s) (e : E) (x₀ : τ)
    (drafter : (S → ℕ → E) → List τ → List τ) (n : ℕ) (m : S → ℕ → E) (p : List τ) (x : τ) :
    ∃ k, n ≤ k ∧ loop M 29 drafter n (feed M m 0 p).1 p [x] = NoLoss.gen (next M e x₀) k (p ++ [x]) := by
  have room : Roomy M 29 := by
    intro s r q h hq
    rcases sizes s with ⟨hw, c, hs⟩ | ⟨hw, c, hs⟩ | hs
    · rw [hs, hs]; exact conv_ring_roomy c r q h (by omega)
    · rw [hs, hs]; exact local_ring_roomy c r q h (by omega)
    · exact fun he => absurd (hs he) (by omega)
  exact loop_eq_plain M (by omega) room e x₀ drafter n _ p x
    (by simpa using good_prompt M (by omega) room e p m [] (good_start M e m))

end IxSpec.DraftLoop
