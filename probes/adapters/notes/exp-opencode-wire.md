# What OpenCode really sends, and what our engine would have to read

Labels: [M] measured now, [S] from a source, [E] estimate with the arithmetic.

## Answer

- **The first request is 7,187 tokens** for a one-line task with OpenCode 2.6.7 and default tools [M]. At 636 tokens/s that is **11.3 s of reading** before the first token [E: 7,187 / 636].
- **With the version and tool settings of the opencode adapter's evaluation (2.2.7), it is 5,325 tokens, 8.4 s** [M tokens; E: 5,325 / 636].
- **Keeping the prefix is a must.** Inside a chat, every request was an exact token-for-token extension of the one before [M]. The next step then reads 16 to 394 new tokens, 0.03 to 0.6 s, instead of 7,272 to 7,997 tokens, 11.4 to 12.6 s, with default tools [M tokens; E time].
- **OpenCode sends requests at the same time.** A title request always started together with the first real one. With two subagents, three requests were open at once [M]. Our engine does one chat at a time, so it needs a queue, and one kept prefix per chat.
- **The current version does not send what the adapter was trained on.** With the same config file, 2.6.7 and 2.2.7 share only the first 428 tokens of the prompt, and tool texts and the tool list differ [M]. Use 2.2.7 when testing the adapter. Whether 2.6.7 lowers its quality was not tested.

## Setup

- Package: `@opencode/cli`, named on the [official install page](https://opencode.ai/docs/) [S]. Current version 2.6.7 [M]. The old npm name `opencode-ai` is still on 1.19.6 [M].
- The [adapter card](https://huggingface.co/harness-hub/Inkling-2-Mini-opencode-adapted) used 2.2.7, with `websearch`, `webfetch`, `task` and `question` off [S]. I ran that config in both versions.
- A stub on 127.0.0.1 gave fixed answers. The project had three small files and no AGENTS.md. No model ran, no GPU.
- Own HOME and config folders. A macOS sandbox blocked all network except localhost, and all file contents in the user's home outside the test folder. So no user instructions or skills got into the prompts.
- Tokens: the local Instruct `tokenizer.json` and the official [chat template](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja). The official tokenizer file has the same SHA-256 as the local one [M].

## The first request [M]

| Part | 2.6.7, default tools | 2.6.7, card config | 2.2.7, card config |
|---|---:|---:|---:|
| Body in bytes | 26,191 | 21,082 | 19,381 |
| Number of tools | 12 | 8 | 9 |
| Tool definitions, tokens | 3,883 | 2,382 | 2,834 |
| System text, tokens | 3,267 | 3,277 | 2,454 |
| User text and frame, tokens | 37 | 37 | 37 |
| **All, tokens** | **7,187** | **5,696** | **5,325** |
| **Reading at 636 tokens/s [E]** | **11.3 s** | **9.0 s** | **8.4 s** |

Tools in 2.6.7: edit, glob, grep, question, read, shell, skill, subagent, webfetch, websearch, write, execute.
In 2.2.7 with the card config: edit, experimental_image_generate, glob, grep, read, shell, skill, write, execute.
The largest one is subagent with 638 tokens. `execute` runs JavaScript that can call more tools; those are described in the system text, not in the tool list.

The title request has 505 tokens, no tools, and takes 0.8 s to read [M tokens; E time]. If it goes first, the main one also waits for the title to be written.

## Whole runs

| Run | Requests | Tokens sent [M] | Keep nothing [E] | Keep only the last request [E] | One kept prefix per chat [E] | Also restart inside a prefix [E] |
|---|---:|---:|---:|---:|---:|---:|
| 2.6.7, one tool call | 3 | 14,964 | 23.5 s | 7,777 = 12.2 s | 7,777 = 12.2 s | 7,776 = 12.2 s |
| 2.2.7, card config, 3 calls | 4 | 16,984 | 26.7 s | 6,153 = 9.7 s | 6,153 = 9.7 s | 6,152 = 9.7 s |
| 2.6.7, card config, 3 calls | 4 | 18,097 | 28.5 s | 6,524 = 10.3 s | 6,524 = 10.3 s | 6,523 = 10.3 s |
| 2.6.7, 4 steps with 6 calls, 2 of them subagents, then a second question | 10 | 57,944 | 91.1 s | 20,162 = 31.7 s | 12,704 = 20 s | 10,598 = 16.7 s |
| 2.6.7, two new chats in the same folder | 6 | 29,895 | 47 s | 15,532 = 24.4 s | 15,532 = 24.4 s | 7,891 = 12.4 s |

Seconds are tokens read / 636. Requests are taken in order of arrival. The model's own last answer is counted as read again; the engine already has it, so real reading is a little less.

- **Keep only the last request:** in run d the subagents pushed out the main chat. It then had to read 7,852 tokens again, 12.3 s, not 394, 0.6 s.
- **Restart inside a prefix:** a second chat in the same folder shares 7,167 of 7,176 tokens [M]. Two different folders with the same config share 6,972 of 7,187 [M], because tools come first and the folder name comes late. A saved copy of the caches after the system text would cut the start of a new chat from 11.3 s to under 0.5 s [E: about 215 / 636, plus loading the copy, not measured].
- The engine notes say the conv inputs can go back at most 29 tokens. So this needs a saved copy at a chosen point; cutting back is not enough.
- **Long tasks:** the card reports 53.4 tool calls per solved SWE-bench Pro task [S]. With one request per call, rereading only the fixed first 5,325 tokens costs 53 × 5,325 / 636 = 444 s; reading them once costs 8.4 s [E]. The growing history comes on top.

## What the server must support [M]

- `POST /v1/chat/completions`, always with `stream: true` and `stream_options.include_usage: true`. No other path was called.
- Fields sent: `model`, `messages`, `tools`, `stream`, `stream_options`, `max_completion_tokens` (not on the title request). It was 16,384 with my 2.6.7 config, which sets that limit, and 32,000 with the card config, which sets none.
- **Not sent:** `temperature`, `tool_choice`, `parallel_tool_calls`, `reasoning_effort`. The server's defaults decide. The official template then uses thinking effort 0.9, also for the title [S].
- Two tool calls in one answer worked: one assistant message with both calls, then two tool messages.
- Streamed `reasoning_content` comes back unchanged in later requests. That keeps the prefix exact.
- `arguments` comes back as a JSON string, but the official template refuses strings. The server must parse it first.
- Subagents run in the background. The main chat goes on at once, and their results arrive later as user messages. Each starts with 2,101 tokens and 6 tools.
- Choose the kept prefix by the header `x-opencode-session-id`: each subagent has its own id there. **In `x-session-id` and `x-session-affinity`, subagents carry the id of the main chat.** The title request carries the main id in all of them, so also compare tokens.

From the docs [S]: OpenCode waits [5 minutes for response headers](https://opencode.ai/docs/providers/). At 636 tokens/s that is about 190,000 tokens of reading [E: 300 × 636], less if requests wait in a queue; sending headers at once avoids it. [Background compaction](https://opencode.ai/docs/compaction/) is on by default and also runs beside the main chat. I did not trigger it.

## Limits

- The stub measures the format and the size, not quality. No adapter was loaded. Closeness in weights is not the same as quality in use either.
- 636 tokens/s was measured on Base with a 1,208-token prompt. It is an assumption for Instruct, for 5,000 to 8,000 tokens, and for steps of 16 to 400 tokens. All times here are arithmetic, not engine runs.
- Tiny project, short paths and answers. Real AGENTS.md files, skills, MCP servers and large files add tokens. The folder path changes the count by a few tokens.
- Only `opencode run --standalone` was tested, not the full-screen interface. The model catalog could not load because the network was blocked; this may change the prompt a little.
- One run per setup. The first request had 7,187 tokens in all three default runs.
- The kept-prefix numbers assume the engine keeps its own token ids and that a real answer renders back to the same tokens. The stub cannot test that.

## Files

- `exp-opencode-wire-requests.jsonl`: all 27 requests. Local paths, user name, session ids and trace ids are replaced; the token counts are from before that.
- `exp-opencode-wire/`: stub, sandbox profile, configs, scripts, both CLI versions. Raw runs and npm cache are deleted. To count again, run `run.sh` first.

All processes I started have ended.
