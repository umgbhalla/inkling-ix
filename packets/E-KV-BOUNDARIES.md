~~~text
id:         E-KV-BOUNDARIES
track:      T-MODEL
module:     engine/tests
status:     claimed
owner:      ix-astra
depends:    none
produces:   Check local KV boundaries across supported prompt sizes
ladder:     L4 [S] engine verification. No production math change.
acceptance: Retain old positions, exercise the live ring and its second wrap, reject an inconsistent shader.
branch:     pk/E-KV-BOUNDARIES
~~~
