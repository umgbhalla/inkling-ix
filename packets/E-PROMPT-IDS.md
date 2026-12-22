~~~text
id:         E-PROMPT-IDS
track:      T-MODEL
module:     engine/Engine.swift and engine/main.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Keep speculative and committed input IDs alive without placeholder writes
ladder:     L4 [S] measured. Restore the input lifetime assumption of DraftLoop without changing model arithmetic.
acceptance: Reproduce a stale cached hit across copy rejection and verify its prompt IDs remain intact while encoding future steps. Match copy and neural continuations and plain state.
branch:     pk/E-PROMPT-IDS
~~~
