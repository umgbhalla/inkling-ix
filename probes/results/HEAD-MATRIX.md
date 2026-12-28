# Head screen on the matrix units for checks of 4 to 8 tokens

Tokens per second with the neural drafter, 128 tokens written, main 99a8fd7 against pk/head-all [M]. The builds take turns, pass 2 swaps which one starts.
Other programs used the CPU during the runs, so no run counts as clean. All 48 pairs wrote the same tokens. `math` and `math-500` are the same prompt, so these are 23 prompts.
Mean gain: 1.20% and 1.11%. 23 of 24 rows faster in each pass.

| Prompt | Pass 1 main | Pass 1 new | Pass 2 main | Pass 2 new |
|---|---|---|---|---|
| summarization-286 | 121.5 | 122.9 | 120.5 | 122.5 |
| qa-367 | 109.5 | 110.2 | 108.9 | 110.3 |
| translation-195 | 147.1 | 148.1 | 146.6 | 148.6 |
| humanities-157 | 103.6 | 104.1 | 103.3 | 104.7 |
| math_reasoning-413 | 206.7 | 208.6 | 208.6 | 209.2 |
| stem-149 | 97.7 | 97.8 | 97.5 | 98.6 |
| rag-535 | 149.1 | 152.3 | 148.8 | 151.6 |
| coding-122 | 124.7 | 126.5 | 125.8 | 126.5 |
| reasoning-108 | 121.8 | 123.7 | 122.4 | 123.5 |
| extraction-131 | 141.8 | 141.8 | 142.2 | 141.5 |
| roleplay-91 | 115.3 | 116.8 | 116.4 | 117.1 |
| math-500-6 | 114.2 | 116.2 | 114.6 | 115.7 |
| writing-85 | 106.9 | 108.1 | 107.5 | 108.2 |
| code-python-36 | 142.0 | 143.8 | 140.2 | 142.9 |
| code-rust-78 | 131.9 | 133.5 | 132.0 | 133.2 |
| code-js-7 | 172.2 | 176.6 | 172.8 | 174.9 |
| math-500-6 | 113.8 | 115.8 | 114.4 | 114.9 |
| instructions-10 | 105.3 | 105.9 | 106.3 | 106.5 |
| json-21 | 148.4 | 150.4 | 149.6 | 150.6 |
| tools-2 | 103.4 | 104.6 | 103.5 | 104.5 |
| math-german-30 | 150.8 | 152.5 | 149.2 | 153.2 |
| math-chinese-3 | 151.8 | 153.8 | 150.6 | 154.6 |
| math-japanese-55 | 101.2 | 102.5 | 102.0 | 102.8 |
| math-telugu-6 | 172.8 | 176.1 | 172.6 | 176.4 |

Same tokens also after 10,000 prompt tokens, and at temperature 0.8, which does not use this screen. Checks of 16 and 29 tokens match plain picks (engine/tests/check_widths.swift).
The first version wrote a wrong token on the Telugu prompt: checks wider than 8 left the head loop early. Fixed, and the test above covers it.
