~~~text
id:         E-THIN-EXPERTS
track:      T-MODEL
module:     engine/kernels/moe.metal
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reduce repeated reads and operations for sparsely used expert tiles
ladder:     L4 [S] measured performance with bitwise equality against current Metal kernels.
acceptance: Measure narrow shapes and whole steps against the same build. Compare every output and model state bit, preserve both formats and all reduction orders. Retain stock on a regression.
branch:     pk/E-THIN-EXPERTS
~~~
