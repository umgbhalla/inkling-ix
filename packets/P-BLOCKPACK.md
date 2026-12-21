~~~text
id:         P-BLOCKPACK
track:      T-WEIGHTS
module:     probes/weights
status:     claimed
owner:      ix-astra
depends:    none
produces:   lossless dense BF16 pack and CPU verification
ladder:     L1 [S] storage only. BlockCode.decode_encode and encode_lt.
acceptance: Verify all official BF16 bytes and report actual payload, header and offset sizes.
branch:     pk/P-BLOCKPACK
~~~
