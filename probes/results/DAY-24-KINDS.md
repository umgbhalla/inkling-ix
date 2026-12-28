# 24 kinds of text, before and after the speed work of 2026-12-28

Tokens per second with the neural drafter, 128 tokens written after each prompt, builds `14f6b62` and `ba7d9fd` in turns, Instruct [M].
Prompts were read in the exact order in both (`IX_EXACT=1`), so that the texts can be compared: all 24 are the same. The order of prompt reading does not change the speed of a written token.
`math` and `math-500` are the same prompt. Single runs, other programs used the CPU. `summarization` is the median of 3 runs, because one run of the new build dropped to 91.3.

Mean 129.8 → 139.5 tokens/s. Mean gain per prompt 7.5%, all 24 faster.

| Prompt | Prompt tokens | Before | After |
|---|---:|---:|---:|
| summarization-286 | 421 | 118.5 | 129.4 |
| qa-367 | 24 | 115.5 | 124.3 |
| translation-195 | 43 | 123.1 | 133.3 |
| humanities-157 | 28 | 94.7 | 104.2 |
| math_reasoning-413 | 52 | 181.2 | 192.2 |
| stem-149 | 47 | 105.6 | 110.8 |
| rag-535 | 699 | 118.9 | 132.0 |
| coding-122 | 29 | 158.5 | 163.7 |
| reasoning-108 | 33 | 124.8 | 132.7 |
| extraction-131 | 191 | 136.0 | 147.7 |
| roleplay-91 | 48 | 116.0 | 126.7 |
| math-500-6 | 34 | 138.1 | 150.4 |
| writing-85 | 41 | 102.2 | 109.5 |
| code-python-36 | 106 | 134.3 | 144.9 |
| code-rust-78 | 141 | 112.9 | 123.6 |
| code-js-7 | 116 | 150.9 | 160.8 |
| math-500-6 | 34 | 138.0 | 149.2 |
| instructions-10 | 35 | 112.8 | 113.5 |
| json-21 | 249 | 134.8 | 148.4 |
| tools-2 | 594 | 111.6 | 123.8 |
| math-german-30 | 53 | 132.1 | 143.0 |
| math-chinese-3 | 53 | 131.9 | 140.8 |
| math-japanese-55 | 82 | 138.0 | 148.9 |
| math-telugu-6 | 112 | 184.9 | 193.3 |
