~~~text
id:         R-BF16-WIDEN
track:      T-REF
module:     ref/ixref/formats.py
status:     claimed
owner:      ix-astra
depends:    none
produces:   Lower the cost of loading official BF16 tensors into the CPU reference
ladder:     L4 [S] numerical reference. Preserve every stored word. No C-mode proof claimed.
acceptance: Exhaust all stored words and compare official values, timings, memory and engine loss.
branch:     pk/R-BF16-WIDEN
~~~
