~~~text
id:         R-HEAD-MEM
track:      T-REF
module:     ref/ixref/head_screen.py
status:     claimed
owner:      ix-astra
depends:    none
produces:   Reuse temporary storage in the CPU output-table builder
ladder:     L4 [S] measured equality of packed bytes and bounds to the existing CPU builder.
acceptance: Preserve operation order and outward row errors. Compare all packed files on the full model, test uneven and zero blocks, and measure peak resident memory and time.
branch:     pk/R-HEAD-MEM
~~~
