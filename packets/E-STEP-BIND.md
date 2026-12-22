~~~text
id:         E-STEP-BIND
track:      T-MODEL
module:     engine/Engine.swift in groups and each
status:     claimed
owner:      ix-astra
depends:    none
produces:   Bind each shared pipeline and argument set only once across the active tokens
ladder:     L4 [S] measured. Preserve the dispatch order, active range, profile stages and token offsets.
acceptance: Test every short width and large prefill against the old host. Check raw state and output ids. Measure wall time and GPU time separately. Keep only measured gains.
branch:     pk/E-STEP-BIND
~~~
