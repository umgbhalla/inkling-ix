~~~text
id:         E-PROMPT-IDS
track:      T-MODEL
module:     engine/Engine.swift and engine/main.swift
status:     built
owner:      ix-astra
depends:    none
produces:   Keep speculative and committed input IDs alive without placeholder writes
ladder:     L4 [S] measured. Restore the input lifetime assumption of DraftLoop without changing model arithmetic.
acceptance: Reproduce a stale cached hit across copy rejection and verify its prompt IDs remain intact while encoding future steps. Match copy and neural continuations and plain state.
branch:     pk/E-PROMPT-IDS
~~~

## Input lifetime

The old circular allocator could reuse the input of a cached command
before the GPU read it. In a replay with the actual draft scheduler, a
miss left a prediction for position 18 in slot 1 [M]. A rejected copy
advanced the allocator to slot 9 [M]. Reusing that prediction and
preparing 8 more commands [S] wrapped the 16-slot ring [S]. The last
placeholder write replaced the selected input before retirement.

Each prompt command now binds a private input buffer retained by Metal.
A prepared step reserves its buffer without writing placeholders. Only
the selected step receives IDs, and only before submission. Direct
prompt calls provide IDs before encoding so visit callbacks remain safe.
Plain decoding still reads the GPU token buffer.

## Regression

Compile `engine/tests/prompt_ids.swift` with the engine Swift sources
except `main.swift`. Run under `ixprobe` with the model and library paths.
The test delays submission until later inputs have been filled. This
reproduces a delayed reader without racing the GPU. On 5b16bfa [S], a
test adapter using the old prepare and fill sequence reported different
keys [M]. The fixed build matched keys, values, history, token and all
generated IDs after each of the selected cached commands [M].

Neural drafting on chat, code and the short reference matched all 384
plain IDs [M]. The separate old and new executables also matched copy
and plain runs, and 244,589,572 bytes of state for 1,208 inputs [M].
No speed claim is made for this correctness change.
