~~~text
id:         P-ENCODE-CPU
track:      T-HW
module:     probes/chunk-mm/encode.swift
status:     claimed
owner:      ix-astra
depends:    none
produces:   Isolate per-thread CPU cost for encoding a verification or prompt step
ladder:     L4 [S] measured. Reuse the production engine solely to encode work.
acceptance: Do not submit any commands. Alternate library order at paired positions. Measure thread CPU time apart from elapsed time and reject invalid dimensions.
branch:     pk/P-ENCODE-CPU
~~~
