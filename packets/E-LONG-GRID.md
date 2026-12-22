~~~text
id:         E-LONG-GRID
track:      T-MODEL
module:     engine prompt attention
status:     claimed
owner:      ix-astra
depends:    E-ATTN-GRID
produces:   Launch only active KV groups for long prompt chunks.
ladder:     Preserve existing attention operation order. Check GPU bits [M].
acceptance: Check the routing boundary and older libraries. Compare scores, hidden states, cache state, token IDs and paired long prompts. Keep short steps unchanged.
branch:     pk/E-LONG-GRID
~~~
