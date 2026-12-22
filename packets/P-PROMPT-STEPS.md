~~~text
id:         P-PROMPT-STEPS
track:      T-HW
module:     probes/chunk-mm/steps.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Extend paired checks to long verification and prompt chunks with separate CPU encoding time
ladder:     L4 [S] measured. Preserve all state comparisons.
acceptance: Preserve short-step mode. Check a full draft width, include partial prompt tails for equality, and exclude warmup, partial and final-head prompt chunks from timing.
branch:     pk/P-PROMPT-STEPS
~~~
