# Adapters and thinking effort for OpenCode

**Lower the thinking effort first. An adapter was not needed on these tasks.** Inkling-2-Mini-Instruct ran in OpenCode through [cli/serve.py](../../cli/serve.py), on one M4 Max with 64 GB. Every number here is measured [M].

Five small tasks, per complete round:

| Version | Complete rounds | Checks passed | Minutes per round | Tokens per round | Of these, thinking |
|---|---:|---:|---:|---:|---:|
| plain, effort 0.9 | 3 | 209 of 210 | 43.4 | 90,673 | 67,392 |
| OpenCode adapter, 0.9 | 3 | 210 of 210 | 23.6 | 51,099 | 32,795 |
| pi + OpenCode combined, 0.9 | 1 | 70 of 70 | 20.6 | 45,083 | 30,180 |
| plain, effort 0.2 | 2 | 139 of 140 | 9.0 | 17,935 | 7,107 |

- **Plain at effort 0.2 wrote 80% fewer tokens** than plain at 0.9. The OpenCode adapter wrote 44% fewer.
- The sixth task, a JSON diff library, was the hardest. Plain at 0.2 solved it in 2 of 2 runs, the adapter in 1 of 3, plain at 0.9 in 0 of 3 and the combined adapter in 0 of 1. The failed runs hit the limit of 900 seconds.
- No version wrote a broken tool call.

Runs that passed every check, and mean tokens per run:

| Task | plain, effort 0.9 | OpenCode adapter, 0.9 | pi + OpenCode combined, 0.9 | plain, effort 0.2 |
|---|---:|---:|---:|---:|
| ledger | 3 of 3, 17,074 | 3 of 3, 6,624 | 2 of 2, 4,877 | 3 of 3, 1,941 |
| ttl | 3 of 3, 15,181 | 3 of 3, 7,655 | 2 of 2, 7,179 | 3 of 3, 3,490 |
| calc | 3 of 3, 20,890 | 3 of 3, 10,527 | 2 of 2, 11,891 | 3 of 3, 3,977 |
| cron | 2 of 3, 20,382 | 3 of 3, 15,484 | 1 of 1, 13,382 | 2 of 2, 3,552 |
| cli | 3 of 3, 17,145 | 3 of 3, 10,809 | 1 of 1, 8,343 | 1 of 2, 4,860 |
| patch | 0 of 3, 26,439 | 1 of 3, 29,739 | 0 of 1, 31,109 | 2 of 2, 27,021 |

## Read this before you use the numbers

- **Six small tasks, at most 3 runs each.** They say nothing about large projects.
- **The runs were stopped early**: 60 of 72 were done. Plain at 0.2 misses cron, cli and patch in round 3. The combined adapter has one complete round.
- **Compare tokens, not minutes.** The GPU clock often fell to about 700 to 940 MHz from about 1,577 MHz during the long runs, and it was not equal for all versions. See [the clock notes](../results/GPU-SLOW-PHASES.md).
- The adapter at effort 0.2 was not run.
- The two adapter versions are folded into the weights: OpenCode at strength 1.25, and the combination at 0.625 each.

## Use it

Add `--effort 0.2` to the `cli/serve.py` command. The default is still 0.9.

## Files

| Path | What |
|---|---|
| [PAPER.md](PAPER.md) | What adapters exist, how they combine, what we measured |
| [bench/results.jsonl](bench/results.jsonl) | All 60 runs, one per line |
| [bench/](bench/) | Tasks, hidden checks, reference solutions and the runner |
| [notes/](notes/) | The separate analyses and reading notes with their scripts and tables |

Give `bench/check.py` absolute paths. The scripts have `/path/to/...` where local folders were: set these first. `bench/run.py` expects the tasks beside it, so move the folders out of `bench/tasks`, and put [cli/opencode.json](../../cli/opencode.json) beside `serve.sh`. The notes were written before the runs, so some say that nothing was tested. Raw tables above 450 KB are left out.
