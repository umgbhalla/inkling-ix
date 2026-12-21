~~~text
id:         E-WEIGHTS-LIFE
track:      T-MODEL
module:     engine/Weights.swift
status:     built
owner:      ix-astra
depends:    none
produces:   Release the mapped checkpoint with the final Metal buffer reference
ladder:     L4 [S] engine. Preserve valid model outputs and arithmetic.
acceptance: Exercise owner lifetimes and repeated load/release. Keep greedy IDs and full prompt trace unchanged.
branch:     pk/E-WEIGHTS-LIFE
~~~

## Lifetime check

The file descriptor closes after mmap. The mapping must remain valid
until Metal releases its last buffer reference, including references
held by encoded commands. Register munmap as the no-copy buffer's
deallocator. The callback uses the page-aligned length from Metal.

`engine/tests/weights_lifetime.swift` creates a tiny synthetic checkpoint.
Keep a buffer after dropping the Swift weights object and read its sample.
After releasing the buffer, use msync on the former address to distinguish
a mapped page from ENOMEM, without reading through a freed pointer.
The original implementation left 12 of 12 mappings live [M]. With the
deallocator, 0 of 12 remained [M]. This is a virtual mapping count.
It does not measure resident memory.

~~~sh
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/Weights.swift engine/tests/weights_lifetime.swift -o /tmp/ix-weight-lifetime
probes/harness/ixprobe weight-lifetime --lease gpu --repeat 1 -- /tmp/ix-weight-lifetime
~~~

The rebuilt CLI on the real checkpoint matched all 128 generated IDs
[M] and the saved 70,606,952-byte prompt trace [M]. These correctness
runs overlapped compilation. Their timings were excluded.
