# probes/speculation

acceptance.py runs the published DFlash2 drafter (ref/ixref/dflash2.py) against the CPU reference and counts accepted drafts.

Status 2026-12-22: **the drafter port is NOT validated.** On Base it drafts slot 1 fairly well and later slots badly
(3 2 1 1 0 0 1 correct of 14 positions, story text). Two explanations are open:
1. A bug in the port. Alternatives tried (theta 1e6, interleaved rotation, forward conv) were all worse.
2. The drafter does not fit Base. Compared with Instruct [M]: layer 10 wq_du rows cos 0.827, embedding rows 0.948, output head rows 0.987.
   The mask token row is the same up to scale, so it is not the cause.

Decider: the same test on Instruct weights, where the publisher reports 3.9-5.0 tokens per step.
Do not quote any acceptance number for Base until then.
