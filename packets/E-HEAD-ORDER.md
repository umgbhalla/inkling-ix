~~~text
id:         E-HEAD-ORDER
track:      T-MODEL
module:     engine/kernels/head_screen.metal
status:     claimed
owner:      ix-astra
depends:    none
produces:   Match each screened or fallback logit to the new dense order and guard the overflow path
ladder:     L4 [S] measured equality to the dense engine logit. Keep the screen conservative.
acceptance: Verify a close token choice, odd and overfull candidate lists, tiny norms, and forced fallback. Compare the rebuilt engine with and without its screen.
branch:     pk/E-HEAD-ORDER
~~~
