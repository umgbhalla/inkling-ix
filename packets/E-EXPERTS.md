~~~text
id:         E-EXPERTS
track:      T-MODEL
module:     engine/experts
status:     claimed
owner:      ix-astra
depends:    none
produces:   single-token router, quantization, experts, combine and paired dense GEMV
ladder:     L4 [S] numerical prototype. Report reference gaps. No exact-engine claim.
acceptance: Execute both weight formats on the official checkpoint. Compare intermediates with ref/.
branch:     pk/E-EXPERTS
~~~

Integration prototype for the shared engine. Follow refmath L23 through
L26 [S] and Q1 through Q6 [S] and X1 through X6 [S]. Supply the host API,
Metal kernels and CPU checks without changing frozen contracts.
