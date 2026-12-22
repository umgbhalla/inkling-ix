~~~text
id:         E-NORM-GRID
track:      T-MODEL
module:     Engine.norm and Engine.control with stream.metal normalization kernels
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reuse the token grid for RMS and paired controller normalization
ladder:     L4 [S] measured. Retain the original lane, accumulation, rounding and token order.
acceptance: Preserve per-token sums, hidden states, state buffers and picks. Compare encoding and GPU time on verification steps and prompts.
branch:     pk/E-NORM-GRID
~~~
