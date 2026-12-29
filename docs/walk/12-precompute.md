# Precompute ideas found during the walk

Sent to ix-lean as trochia #1721.

- **P1: embedding-norm table.** x0 = RMSNorm(embed[id]) depends only on the id, so one 0.926 GB table can replace the lookup and the norm. It is exact: the same op, run ahead. In standard terms this is *constant folding*.
- **P2: first-layer projections per id.** At layer 0 the depth mix is the identity (B is empty), so h, and the q/k/v/r/gate/sink projections, are pure functions of the id. A table by id skips the 39.6 MB matmul. Precomputing the first layer by token is a known idea (Graef, arXiv 2402.13388, from memory). Folding the norm gain into the next weight is *norm / gamma folding* (like BatchNorm folding): mathematically equal but with different rounding, so it is lane B.

Status: main has `3243e86 Layer 0 from a table by token id, embedding norm in one kernel` and `ca7da57 Record the table of layer 0`. See those commits and probes/results for the measured effect.
