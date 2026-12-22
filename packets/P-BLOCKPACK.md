~~~text
id:         P-BLOCKPACK
track:      T-WEIGHTS
module:     probes/weights
status:     built
owner:      ix-astra
depends:    none
produces:   lossless dense BF16 pack and CPU verification
ladder:     Scalar proofs [S] in BlockCode. Byte round-trip of the C codec [M].
acceptance: Verify all official BF16 bytes and report actual payload, header and offset sizes.
branch:     pk/P-BLOCKPACK
~~~

All 994 [M] BF16 tensors decoded byte for byte, including vision, padding
and embeddings. The 6 [M] CPU tests pass, including independent width and
maximal-offset vectors. See [the format and counts](../probes/weights/blockpack/README.md).
The proof applies to scalar coding. The implementation is tested.
This is a storage result. No speed or model-output claim.
