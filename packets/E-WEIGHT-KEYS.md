~~~text
id:         E-WEIGHT-KEYS
track:      T-MODEL
module:     engine/Weights.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Store tensor names relative to the model prefix at load time
ladder:     L4 [S] measured. Preserve checkpoint storage, tensor names and model output.
acceptance: Preserve offsets and shapes for the entire base model and drafter. Check empty and nonempty prefixes, missing names, buffer lifetime, command encoding and load costs.
branch:     pk/E-WEIGHT-KEYS
~~~
