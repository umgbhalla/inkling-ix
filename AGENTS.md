# Agent rules for inkling-ix

- Read spec/00-principles.md first. The exactness ladder and readability laws are hard rules.
- Work in packets (spec/11-parallel-build.md). One packet per branch `pk/<id>`, one git worktree each.
- Swarm protocol: spec/12-swarm.md. Claim packets from packets/BOARD.md.
- Use mbx (mr-boxington) for Cargo builds so worktrees share the compile cache.
- Never change a frozen contract inside a feature packet.
- Never weaken a test or vector to make it pass.
- Use rg, not grep/find.
- Label every number [M] measured, [S] source, [E] estimate.
- Private Apple API work stays in ix-apple-private behind feature private-apple. Never disable SIP or change system settings without the user's approval.
- refsrc/ is read-only vendored reference code.
- Power budget: this is a MacBook on a ~90–100 W adapter. Never run sustained full CPU/GPU load. Builds run as `taskpolicy -b nice -n 19 <cmd> -j 2` (E-cores). GPU work only via probes/harness/ixprobe, short runs. Never build Mathlib from source (use `lake exe cache get`).
- Cleanup: delete build junk you created (target/, .lake build outputs you no longer need, scratch). Run `scripts/cleanup.sh` after big builds.
- Agent comms: .comms/README.md (names, log, rex ping).
