~~~text
id:         E-LOCAL-KV
track:      T-MODEL
module:     engine
status:     claimed
owner:      ix-astra
depends:    none
produces:   Bounded local KV rings with full global history in the serial engine
ladder:     L4 [S] engine. Preserve all arithmetic and time order. No C-mode proof claimed.
acceptance: Check allocation sizes, disjoint visits, wraparound, tracing and paired decode against full storage.
branch:     pk/E-LOCAL-KV
~~~
