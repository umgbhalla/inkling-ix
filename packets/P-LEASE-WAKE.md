~~~text
id:         P-LEASE-WAKE
track:      T-HW
module:     probes/harness
status:     claimed
owner:      ix-astra
depends:    none
produces:   Event-driven wake on lease release
ladder:     Harness timing only. No numerical change.
acceptance: Wait for the named lease, recheck idleness and ownership, honor max wait, measure handoff.
branch:     pk/P-LEASE-WAKE
~~~
