~~~text
id:         E-KV-BOUNDARIES
track:      T-MODEL
module:     engine/tests
status:     built
owner:      ix-astra
depends:    none
produces:   Check local KV boundaries across supported prompt sizes
ladder:     L4 [S] engine verification. No production math change.
acceptance: Retain old positions, exercise the live ring and its second wrap, reject an inconsistent shader.
branch:     pk/E-KV-BOUNDARIES
~~~

## Checks

Keep the window fixed at 1,024 positions [S]. The independent expected
ring adds the host's maximum chunk size. The layout test checks that
the host uses exactly that size and verifies every visit address through
the second wrap. The Metal test uses the expected size to seed the same
chronological window at different offsets. It includes all the historical
positions and both sides of each current wrap. It also verifies that a
global visit keeps row zero at a multiple of the ring size.

Compile both tests as described in `engine/README.md`. Run the shader
test through ixprobe. The same test files passed against both builds.

| Host revision [S] | Chunk [S] | Ring rows [M] | KV bytes at capacity 8,192 [M] |
|---|---:|---:|---:|
| 1bfd972 | 32 | 1,056 | 441,450,496 |
| 5a88fe0 | 128 | 1,152 | 457,179,136 |

Swapping the host and shader builds in either direction correctly failed
at position 1,056 [M]. The current host also rejected the old serial
library at position 1,024 [M]. The positive tests check the original
score and attention output bytes. No speed claim. Some shader checks
overlapped CPU compilation.
