# Why does one token need 5 GB?

Reading weights from RAM to the GPU limits writing, so bytes are the only cost that counts. Four ways to need fewer, on the original weights.
Scripts: `offline.py` (1,600 tokens of dumped real text), `exits.py` (reference model, 320 tokens of the same text).

| Idea | Deciding number [M] | What it could save at best [E] | Verdict |
|---|---|---|---|
| Loop as a pipeline: 3 tokens on 3 passes share a sweep | guess after pass 1 is right 59.7%, after pass 2 66.2% | about 1.7 sweeps of 3.6 GB per token = 6 GB, more than 5.09 | dead, guesses too weak and too dear |
| Same, starting the top 5 guesses | final token in the top 5 after pass 1: 84.1% | about 1.25 sweeps of 5 GB | dead |
| Skip weights whose input rounds to 0 | 8.3% of inputs, 21.7% of middles, 0 in the 8-bit layers | 4% of the bytes of a token | small |
| Compute only what changed between passes | 1.2 to 1.4% of expert inputs are equal | nothing | dead |
| Pack expert weights tighter | 3.97 bits of content in 4 bits (WEIGHT-ENTROPY.md) | nothing | dead |

Sharing of experts: one token over 3 passes uses 14.0 different experts of 24 picks, three tokens on three passes 17.0, three neighbours on one pass 16.9.
So the wave saves as much as three ordinary neighbours, not more. Its only advantage was a free source of guesses.
The wave order itself is proved exact in `lean/spec/IxSpec/Wave.lean`.

What is left above 100 tokens per second: better guesses from a much cheaper source, or several texts at once.
