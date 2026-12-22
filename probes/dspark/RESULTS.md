# The published DSpark drafter on Instruct: slower than DFlash2 on short prompts

Port of the published weights, nothing trained. First 128 tokens, same tokens as plain writing on every prompt. All [M].

| Prompts | Plain | DFlash2 (incoai) | DSpark |
|---|---:|---:|---:|
| 4 HumanEval prefixes | 66.8 tokens/s | 111.2 | 97.5 |
| 10 MT-Bench first questions | 61.3 | 92.3 | 74.5 |

- A DSpark draft takes 5.5 ms against 3.5 to 3.8 ms, and fewer of its guesses are kept: 4.55 against 4.75 tokens per check, and 3.00 against 3.82.
- The Mac was warm in this series, so compare the columns with each other, not with other reports.
- **Open:** on the three long prompts that finished in an earlier version, DSpark was slightly ahead, 66.8 against 64.2 tokens/s. Too few to decide.
- About 2.4 ms of each draft is the full output head. A shortlist, as DFlash2 has here, would cut most of that. Not built.

The code is not in `main`, because it lost and would add a second drafter design to maintain.
