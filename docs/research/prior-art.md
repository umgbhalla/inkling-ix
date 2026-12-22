# Prior art for checking inference

Use [the offline workflow](offline-headroom.md) for worked examples,
local measurements and scope limits. See [megakernels](megakernels.md)
for Metal implementations and synchronization tests. The distinctions
below matter when choosing a reference.

| Source | Question it addresses | Relevance here |
|---|---|---|
| [FlashProve report](https://www.anthropic.com/document/flashprove-technical-report) and [prototype](https://github.com/anthropics/FlashProve) | Does a reply pass a scoring rule tied to a committed model? | A provider receipt solves a separate problem. Our checks run at build and experiment time. |
| [TensorLean paper](https://arxiv.org/abs/2612.05654) and [code and bug list](https://github.com/TensorLean/TensorLean) | Does PTX satisfy a specification including memory access and numerical conditions? | The paper reports 1,180 proved instances out of 2,078 and 66 distinct bugs in the study [S]. The repository adds 6 other bugs to reach 72 [S]. Metal requires its own semantics. |
| [Rattle](https://github.com/anthropics/rattle) and [its x86 model](https://github.com/anthropics/rattle/tree/main/x86-model) | How can a checker represent machine behavior and system interfaces? | A precedent for stating what the machine is assumed to do. Its instruction model targets a different architecture. |
| [SCCL](https://arxiv.org/abs/2008.08708) and [MSCCL tools](https://github.com/microsoft/msccl-tools) | Can a communication schedule be optimal under given capacities and links? | Specify jobs, capacity and cost. An optimality claim expires when that model changes. |
| [SOLAR](https://arxiv.org/abs/2606.26383) and [code](https://github.com/NVlabs/SOLAR) | What work and movement does a particular workload require on a given chip? | Check the workload, counting rules and hardware calibration independently. |
| [Paras Chopra's Metal post](https://x.com/paraschopra/status/2133177883527176400) | A reported Lean-guided local speedup. | We could not verify the source or workload here. Exclude the reported speed from the baseline. |

The visit graph constrains logical work. Routes, shortlisted vocabulary
rows, memory reuse and scheduling determine how much work runs. For
performance decisions, measure on the target machine with the same
compiler and prompt. For exactness, use the
[project ladder](../../spec/00-principles.md).
