# Lossless compressibility of the official Base weights [M]

Script: probes/weights/bf16_entropy.py (numpy, one thread). Bytes are weighted by loop repeats (layers 6-17 count 3x).
Scope: text bf16 tensors >= 1 MB, embed excluded. 3.503 of the ~3.66 GB dense + unembed read per token.

| Coding | bits / weight | GB / token |
|---|---|---|
| raw bf16 | 16 | 3.503 |
| simple block code: 64 weights, shared max exponent, one width per block, sign+mantissa raw | 11.7 | 2.563 |
| ideal exponent entropy coding | 10.6 | 2.313 |
| ideal joint entropy | 10.5 | 2.296 |

NVFP4 expert codes: 3.97 bits of entropy per 4-bit code (layers 0, 10, 19 sampled). Nothing to gain there.
Block-code size includes the 12-bit block header, not the offset table needed for variable-width blocks.
NOT measured: GPU decode cost of the block code.
