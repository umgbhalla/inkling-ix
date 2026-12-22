~~~text
id:         R-HEAD-PACK
track:      T-REF
module:     ref/ixref/head_screen.py
status:     claimed
owner:      ix-astra
depends:    none
produces:   Write a group of signed output codes as contiguous little-endian bytes
ladder:     L4 [S] same quantized codes, outward bounds, metadata and physical layout.
acceptance: Verify all code positions and every packed file against the earlier builder. Preserve custom widths and bit counts. Measure preparation time and peak memory.
branch:     pk/R-HEAD-PACK
~~~
