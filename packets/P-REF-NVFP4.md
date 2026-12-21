~~~text
id:         P-REF-NVFP4
track:      T-REF
module:     ref/ixref/formats.py
status:     built
owner:      ix-astra
depends:    none
produces:   reuse the unpacked NVFP4 lookup allocation
ladder:     L4 [S] numerical reference. Preserve existing arithmetic. No C-mode proof claimed.
acceptance: Paired decode time, bitwise tests, identical reference y and loss on France fixture.
branch:     pk/P-REF-NVFP4
~~~

## Why the array can be reused

The packed matrix is an integer index array. NumPy creates a fresh array
for the indexed lookup. Reinterpreting its pairs as floats does not alias
the global table. The order and dtype of the scale and multiply in
refmath Q1 [S] are unchanged.

## Reproduce the numerical check

Run from the packet root with the official Base directory in MODEL.
Use the main checkout's ixprobe CPU lease and memory lease, a private
output directory and the project's low-priority policy. Run the same
command on the parent and the change. Command arguments below are [S].

~~~sh
printf %s 'The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is' > "$TMP/france.txt"
VECLIB_MAXIMUM_THREADS=2 python ref/run.py "$MODEL" --text "$TMP/france.txt" --max-tokens 64 --dump "$OUT"
~~~

Compare dtype, shape and byte strings for each saved array using
`numpy.load`. Also test every packed code byte, signed zeros and strided
matrices against the previous function. Mutating the returned array must
leave the nibble table and subsequent calls unchanged.

## Results

Mac16,6 [M], build 25F84 [M], NumPy 2.5.5 [M]. Paired CPU decode on
the first 12 [M] experts of layer 10 [S], alternating implementation
order. All output words matched. On the clean run with idle GPU, the
median for W13 [S] went from 31.185 ms to 29.095 ms [M]. For W2 [S]
it went from 15.171 ms to 14.698 ms [M]. This removes explicit copies
of 21233664 and 10616832 bytes [M] respectively.

The 26-token [M] France run reproduced loss 1.114 [M] and top-1 [S]
accuracy 0.840 [M]. All 6 [M] saved reference arrays matched byte for
byte, including y, loss, ids, zero_in, zero_mid and tokens. The full
run had competing CPU work. Its time is excluded.

Run `python3 ref/tests/nvfp4_lookup.py` for the model-free regression.
