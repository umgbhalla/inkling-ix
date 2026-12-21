# 09. Agent prompts

Prompts for agents building packets. Every agent also follows AGENTS.md.

## Base prompt (prepended to every packet)

~~~text
You are building packet <ID> of inkling-ix. Read: AGENTS.md, spec/00-principles.md,
the packet card packets/<ID>.md, and only the spec files it links.
Rules:
- Build only what the card says. Touch only the module it names.
- Depend only on frozen contracts at the versions listed. If a contract is wrong, stop and
  write a contract-change note; do not work around it.
- Code must read like the equation it implements; cite refmath equation numbers in comments.
- Label every number [M]/[S]/[E]. Never claim exactness without the ladder level and its evidence.
- Done means: acceptance in the card passes in isolation, with output pasted in the PR.
- If acceptance cannot pass, report the failing output plainly. Do not weaken tests.
~~~

## Track prompts

**T-REF (reference op).** "Implement <op> in ix-ref for profiles X64 and C, transcribing refmath eqs <n..m> line by line. Every rounding point comes from cspec. Write vectors for the op from 3 real prompts + edge cases (zero, max norm, window boundary). Cross-check X64 against refsrc/sglang code paths cited in refmath."

**T-KERN (Metal kernel).** "Implement <op> variant <M=1|M≤8|prefill> in Metal, including cspec.h. Match ix-ref C bitwise on all vectors. Then optimise against the cost-model bound from ix-hwmodel without changing the reduction tree. Report bytes moved, time [M], bound [E]."

**T-PROOF (theorem).** "Prove theorem <id> as stated in spec/04 in lean/Proofs. No new axioms, no sorry. Restate the theorem if it is false and explain why with a counterexample. Link the Rust function(s) it covers."

**T-HW (probe).** "Implement probe <id>: method from spec/05. Repeat until stable within 3%; record fingerprint and thermal state; write into machine.json schema C-MACHINE."

**T-INTERP.** "Implement HookIR term <term> / lens <lens> / reducer <name>. Prove or test the hook law it touches (H1–H5). Show the identity-hook run is bitwise equal to the no-hook run."

**T-BENCH.** "Run baseline <B2 system> on the workload grid with the fixed prompt set; record manifest; produce accuracy metrics vs B0 when available."

**T-PRIV.** "Run private-API experiment <PV-id>. Read-only discovery first. Record macOS build. Never disable SIP, never change system settings without asking. Fill the experiment card."

## Review prompts

**Readability reviewer.** "Can a reader follow this file against its refmath equations without other files open? List every place they cannot."

**Exactness reviewer.** "Find any change in rounding order, reduction tree, dtype or accumulation vs cspec. Each one is a blocker unless the packet is labelled L4."

**Red team.** "Try to make this packet's acceptance pass while the code is wrong. If you can, the acceptance is too weak; say how."
