# Documents

- [How the engine works](HOW-IT-WORKS.md): the model, the shortcuts, one real round drawn step by step.
- [What Lean proves](PROOFS.md), and what is only tested.
- [Experiments](EXPERIMENTS.md): every checkpoint, and the ideas that lost.
- [Walk through layer 0](walk/README.md): one sentence through every operation of layer 0, with real weights, pictures and history.

## Research and measurements

- [Offline verification and hardware headroom](research/offline-headroom.md) explains what we can prove and what we need to time.
- [Megakernels on Apple GPUs](research/megakernels.md) compares scheduling choices with local controls.
- [Prior art](research/prior-art.md) compares the questions that different verification projects answer.
- [Research gaps](../spec/13-research-gaps.md) tracks open questions. Close a gap with a packet and tag results [M], [S] or [E].
- [Metal features](research/notes/metal-undoc.md) links to [probe evidence](../probes/results/METAL-UNDOC.md).
- [Metal performance notes](research/notes/metal-perf2.md) collect earlier experiments.
- [Workflow plan](research/PLAN_FINAL.md) and [earlier draft](research/PLAN_v1.md) are historical references. The timeline is no longer in use.

## Design documents

The specs were written before the engine and describe more than is built, including a Rust workspace that does not exist yet.

| File | What |
|---|---|
| [00-principles](../spec/00-principles.md) | Exactness ladder, readability rules |
| [01-model](../spec/01-model.md), [refmath](../spec/refmath.md) | The model as maths |
| [02-modules](../spec/02-modules.md), [03-features](../spec/03-features.md) | Planned modules and features |
| [04-verification](../spec/04-verification.md), [16-formal-system](../spec/16-formal-system.md) | Proof strategy and the end-to-end theorem |
| [05-hwmodel-search](../spec/05-hwmodel-search.md), [15-perf-search](../spec/15-perf-search.md) | Hardware model and speed search |
| [06-interp](../spec/06-interp.md) | Looking inside the model |
| [07-bench](../spec/07-bench.md) | Benchmarks |
| [08-apple-private](../spec/08-apple-private.md) | Private Apple interfaces |
| [09-agent-prompts](../spec/09-agent-prompts.md), [11-parallel-build](../spec/11-parallel-build.md), [12-swarm](../spec/12-swarm.md) | How several agents build this together |
| [10-behaviour](../spec/10-behaviour.md) | Planned command line behaviour |
| [13-research-gaps](../spec/13-research-gaps.md) | What is not known yet |
| [14-attention](../spec/14-attention.md) | Attention shortcuts |
| [17-strategy](../spec/17-strategy.md), [18-moonshots](../spec/18-moonshots.md) | Strategy, ideas and their results |
| [GOAL](../GOAL.md) | Targets, order of work, stop tests, budget |
| [20-design](../spec/20-design.md) | The system design: network and Mac in Lean, everything else generated |
| [21-prompt-attention](../spec/21-prompt-attention.md) | FlashAttention taken apart for this Mac, what Lean proves, and the shared-read kernel |
| [19-compounding](../spec/19-compounding.md) | The next big changes, and the proof rule each must pass |
