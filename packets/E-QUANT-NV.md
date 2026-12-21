~~~text
id:         E-QUANT-NV
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     claimed
owner:      ix-astra
depends:    none
produces:   reduce activation peaks across SIMD groups in quant_nvfp4
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Match both activation widths, the saved greedy IDs and full trace. Time paired decode.
branch:     pk/E-QUANT-NV
~~~
