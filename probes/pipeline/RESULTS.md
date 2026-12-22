# Instruct speed on one M4 Max [S]

**Keep the existing DFlash2 and copy policy.** WaveFront and CopyLoop
finished close to each other. None of the 12 live variants [M] improved
the time-weighted HumanEval rate over plain. The additional checks and
refills left them well behind the existing adaptive drafter.

These are L4 comparisons [S] against the same Metal engine, on the
historical Inco AI DFlash2 configuration. A later Red Hat port and
expert-layout change have their own comparison in the D-NARROW research
notes. No run here changes the production inference path.

## Live decode

The measurements below are [M]. Each arm used the same 4 raw
[HumanEval](https://github.com/openai/human-eval/blob/463c980b59e818ace59f6f9803cd92c749ceae61/data/HumanEval.jsonl.gz)
prefixes, 128 output tokens per prefix [S], greedy and one request at a time.
The first token came from prefill, leaving 508 timed tokens per arm [M].
The stock CLI rounds its rate to one decimal place [S]. Each pipeline row
uses the normal final layers on the shallow path. K is a copied-tail limit [S].

| Arm | tok/s | Wall ms/tok | GPU ms/tok | Checks | Sweeps | tok/check |
|---|---|---|---|---|---|---|
| Plain | 70.80 | 14.12 | 13.97 | 508 | - | 1.00 |
| Stock DFlash2 + copy | 135.90 | 7.36 | 6.95 | 119 | - | 4.27 |
| WaveFront | 67.61 | 14.79 | 12.76 | 508 | 636 | 1.00 |
| LoopSpec | 65.32 | 15.31 | 13.68 | 508 | 612 | 1.00 |
| CopyLoop, K=2 | 67.44 | 14.83 | 13.10 | 349 | 477 | 1.46 |

A sweep advances the mixed pipeline by one pass. Stock target calls run all
passes. All 56 selected prompt and arm combinations [M] passed the harness and
thermal guards. All 9,088 output IDs across 71 completed live attempts [M]
matched plain, including the attempts excluded from timing. This check concerns
the same engine. It says nothing about the correctness of the generated code.

## Why checking extra tokens can save time

Plain sent 508 inputs through the target in 508 calls [M]. The stock
policy used 94 neural rounds, 16 copy rounds and 9 single steps [M].
That adds up to 119 target calls [M]. Each call processes its anchor.
Together the calls also checked 459 proposed positions and kept 389 [M].
Each call also provides the next target token, giving the same 508 timed
outputs [M]. A call can share work across positions even when a later
guess is discarded.

The counts below are computed from the live work records [M]. A visit
means running one layer for one position. The prelude and coda have 6
layers each [S], and a core pass has 12 layers [S]. Adapted rows include
their separate prelude. The table excludes the vocabulary head, the
separate DFlash2 network and prompt processing. The live wall times above
include all decode work. Visits measure neither FLOPs nor memory traffic.

| Method | Visits | Visits per timed output |
|---|---|---|
| Plain | 24,384 | 48.00 |
| DFlash2 + copy | 27,744 | 54.61 |
| WaveFront | 31,008 | 61.04 |
| WaveFront with P1 | 39,168 | 77.10 |
| LoopSpec | 35,040 | 68.98 |
| CopyLoop with short tails | 44,292 | 87.19 |

Separate diagnostics for the first prompt measured 3.71 ms per neural
proposal call and 28.90 ms per speculative target check [M]. There were
26 such checks and 6 scalar calls [M]. These timers have different
denominators from time per output. The full check is the first place to
look for more speed in this configuration.

## Why sharing work did not win

* WaveFront used 1.21 fewer GPU ms per token [M]. The interval outside recorded
  GPU work grew from 0.15 ms for plain to 2.03 ms for WaveFront [M]. The probe
  waits after each sweep. Plain can submit the following step early. Holding
  WaveFront's measured GPU durations fixed and deleting all other time gives
  78.4 tok/s [E]. This isolates one possible scheduling improvement.
* LoopSpec's second proposal won 24 of 50 forks [M]. It saved 24 sweeps [M],
  while mean time per checking sweep rose from 12.33 to 13.17 ms [M].
* CopyLoop screened 674 copied candidates, retained 251 at the shallow exit
  and committed 159 [M]. At K=2 [S] it reached 91.3 tok/s on HumanEval/2
  versus 72.7 plain and 144.0 with DFlash2 [M]. The model wrote nearly
  identical assertions for `truncate_number`. That case rewards copying.
* The [P1 adapter](https://huggingface.co/tarat122/inkling-selfspec-p1-draft)
  improved WaveFront's primary guesses from 444 to 477 correct out of 504 [M].
  Its checking sweeps averaged 14.56 ms [M] before any refill cost. Live
  throughput fell to 62.41 tok/s [M]. Bypassing the early final layers was
  worse, at 37.58 tok/s [M].

## Perfect guesses

The original estimate of 105 tok/s [E] was high for this implementation.
Recorded continuations supplied every proposal, while the full verifier still
computed each output. All 20 selected control runs [M] matched plain with no
restarts. These are measurements of known text, not live throughput estimates.

| Schedule and readout [S] | tok/s [M] | Checks [M] | Sweeps [M] |
|---|---|---|---|
| WaveFront with early final layers | 79.69 | 508 | 516 |
| WaveFront direct | 75.52 | 508 | 516 |
| WaveFront without any early readout | 90.28 | 508 | 516 |
| LoopSpec with early final layers | 74.35 | 508 | 516 |
| CopyLoop with early final layers and K=2 | 89.32 | 346 | 354 |

The first WaveFront control and the free one differ by 1.47 ms per decoded
token [M]. The free control also avoids every restart. These schedules still
advance a full target position for every output. CopyLoop also checks copied
tails in parallel. Its source lookup remains limited to tokens already present.

## Interpretation

The largest interruption occurred in a CopyLoop P1 arm with K=6 [S]. GPU
utilization dipped to 1% [M] between busy samples despite a clean harness flag.
That prompt measured 18.54 tok/s and a separate repeat measured 49.14 tok/s [M].
The original aggregate stays at 38.08 tok/s [M]. Substituting the repeat
would yield 55.99 tok/s [E], still below plain. A sampled activity trace
does not identify why a pause occurred.

## Output and cache checks

All 109 selected cells [M] passed. Across 127 completed attempts [M],
including controls and excluded timings, all 14,832 output IDs [M] matched
plain. All 29 non-plain live-state comparisons [M] matched the first
clean plain reference in their group. The audit lists another 10 attempts
[M] that ended before they produced an output.

The separate end-of-answer and wrap tests each covered 8 paths [S].
They included plain, stock, the three coda policies and their P1 variants.
The stop case ended on the intended ID 200006 after 40 outputs [M].
The wrap case generated 48 outputs after a 1,268-token prompt [M],
crossing the 1,280-row local ring [S]. All 17 completed attempts on
these cases [M] matched the archived Instruct IDs and active state digests.
The scheduler also passed 3,528 CPU cases [M]. These measurements test
agreement with this engine on these inputs. They do not prove equivalence
to an upstream implementation or to every possible execution.

The agreed early stop uses the time-weighted comparison over the whole
HumanEval group. MT-Bench and long SpecBench rates were not measured for
these losing arms. The [measurement guide](README.md) covers implementation,
reproduction, timing boundaries and the separate correctness checks.
The local evidence folders are in the sibling checkout under
`inkling-ix-perf/drafters/{wavefront,loopspec,copyloop}`.
