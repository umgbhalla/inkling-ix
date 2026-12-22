~~~text
id:         E-MOE-GRID
track:      T-MODEL
module:     Engine.swift MoE calls, moe.metal and stream.metal sum_experts
status:     claimed
owner:      ix-astra
depends:    none
produces:   Share one dispatch per independent MoE operation across the active tokens
ladder:     L4 [S] measured. Preserve each token's reduction, quantizer rounding and expert order.
acceptance: Keep the existing scalar route, activation, and sum arithmetic. Compare prompt and verification state at short and long widths and measure encoding, GPU and wall costs.
branch:     pk/E-MOE-GRID
~~~
