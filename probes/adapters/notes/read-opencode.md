# OpenCode as a client: what a local server must do (reader notes)

Labels: [M] measured now, [S] source, [E] estimate with the arithmetic. Source code read at tag v2.6.7 (released 2026-12-22). I read the code; I did not run OpenCode. Wire captures marked "sibling" come from exp-opencode-wire.md in this folder, not from me. Only that run's stub was talked to, never our engine.

## Short answer

One endpoint is enough: a streaming POST /v1/chat/completions. The hard parts are not the HTTP layer. They are (1) turning Inkling's blocks into OpenAI tool calls and back without changing tokens, (2) keeping prefixes, (3) queueing overlapping requests, (4) returning the right "too long" error.

## Must have

1. POST {baseURL}/chat/completions. OpenCode always sends stream:true, and stream_options.include_usage by default. [S https://github.com/anomalyco/opencode/blob/v2.6.7/packages/ai/src/protocols/openai-chat.ts]
2. SSE "data: {json}" chunks with choices[0].delta, then a finish_reason, usage, then "data: [DONE]". A stream without finish_reason is an error by default. Use stop, length or tool_calls. An unlisted reason becomes "unknown", and the step then fails. Send no tool delta after the finish reason. [S same file, and https://github.com/anomalyco/opencode/blob/v2.6.7/packages/core/src/session/runner/step.ts]
3. Tool calls as delta.tool_calls[] with index, id, function.name and function.arguments as pieces of a JSON string. id and name must arrive before the finish. Use a new unique id per call: a repeated one is treated as a fault. Several calls per answer must work; the system prompt asks for parallel calls. [S openai-chat.ts, publish-stream-event.ts, system.txt]
4. Thinking in delta.reasoning_content. OpenCode sends it back in the field it saw. Use reasoning_content, not reasoning: the official Inkling template reads only reasoning_content. [S openai-chat.ts; https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/chat_template.jinja]
5. usage.prompt_tokens and completion_tokens. Compaction uses the measured count of the last answer. Optional: prompt_tokens_details.cached_tokens and completion_tokens_details.reasoning_tokens. [S openai-chat.ts, compaction.ts]
6. max_completion_tokens (not max_tokens) for a custom local provider. Default 32,000 when no output limit is configured. Return finish_reason "length" at the limit; OpenCode then asks the model to go on, at most twice in a row. [S openai-chat.ts, model-request.ts, runner/llm.ts]
7. Own defaults for sampling. The sibling captures hold no temperature, tool_choice, parallel_tool_calls or reasoning_effort. The model's generation_config says temperature 1.0 [M, local file], the template says effort 0.9 [S], and the adapter was tested at temperature 1.0 [S card].
8. Too-long prompts: HTTP 400 with {"error":{"code":"context_length_exceeded","message":"This model's maximum context length is N tokens. ..."}}. OpenCode then compacts and retries once. The code alone is enough; the message also matches one of its patterns [M, tested the pattern]. [S https://github.com/anomalyco/opencode/blob/v2.6.7/packages/ai/src/provider-error.ts]
9. Overlapping requests: hold them in a queue. Send headers at once. The title request starts beside the first main one; subagents always run in the background; background summaries run beside the chat. [S runner/llm.ts, subagent.ts, compaction.ts]. Sibling capture: up to 3 open at once.
10. Stop generating when the client disconnects. Pressing stop interrupts the stream. [S step.ts; the need on our side is my inference]

## Nice to have

- GET /v1/models: not needed for a custom provider with its models listed. The built-in "vllm" provider does call /health and /v1/models, wants owned_by "vllm" and max_model_len, and starts with tools OFF. So use a custom provider. [S https://github.com/anomalyco/opencode/blob/v2.6.7/packages/core/src/plugin/provider/vllm.ts; https://opencode.ai/docs/providers/]
- tools: [] can arrive when the history has tool calls but no tool is active. Accept it. [S openai-chat.ts]
- Images: custom models default to text+image input, so OpenCode may send image_url parts. If the engine is text only, set capabilities.input to ["text"]. [S https://github.com/anomalyco/opencode/blob/v2.6.7/packages/schema/src/model.ts]
- Unknown fields and headers should be ignored.
- 429 is retried, up to 10 times, about 84 s of waiting in total, so a queue is better than "busy". [S https://github.com/anomalyco/opencode/blob/v2.6.7/packages/core/src/model-retry.ts]

## What Inkling needs

Prompt order: tool list, leading system messages, effort line, chat.

- Tools: <|message_system|>tool_declare<|content_xml|>[sorted compact JSON]<|end_message|>
- Effort: <|message_system|><|content_text|>Thinking effort level: 0.9<|end_message|>, before the first non-system message.
- Thinking: <|message_model|><|content_thinking|>...<|end_message|>
- Text: <|message_model|><|content_text|>...<|end_message|>
- Call: <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|>
- Tool result: <|message_tool|>NAME<|content_text|>...<|end_message|>. OpenCode sends only tool_call_id, so the name must be looked up from the earlier call.
- End of the assistant turn: <|content_model_end_sampling|> (id 200006, the eos id in the local generation_config [M]). <|end_message|> ends a block only. Stopping there would cut off later calls.
- No generation prefix: the model writes its own <|message_model|>. [S https://github.com/vllm-project/vllm/blob/main/vllm/renderers/inkling_encoding.py]
- arguments arrives as a JSON string; the template raises an error on strings. Parse it first.
- File text that contains marker spellings must be encoded as plain text, never as special tokens. vLLM does this for Inkling 2. [S https://github.com/vllm-project/vllm/blob/main/vllm/renderers/inkling.py]

### Prefix trap: argument order

The template sorts argument keys. OpenCode keeps the order the model wrote. The edit tool lists path, oldString, newString [M, capture]; sorted, that is newString, oldString, path [M]. If the model writes any other order or spacing than the sorted compact form, the rendered history differs from the tokens in the cache, from that call on. Safe way: keep the generated token ids per call id and reuse them when the parsed content is equal. How often the model writes unsorted keys was not measured. The conv caches can only step back a little (sibling note: 29 tokens), so a mismatch means a long reread.

## Compaction numbers

Ceiling = window - max(15% of window, 16,000). Background summary starts min(60,000, half of (ceiling - first prompt)) before it. First prompt 7,187 tokens (sibling capture). [E, formula from https://github.com/anomalyco/opencode/blob/v2.6.7/packages/core/src/session/compaction.ts]

| limit.context | compacts at | background summary starts near |
|---:|---:|---:|
| 32,768 | 16,768 | 11,978 |
| 65,536 | 49,536 | 28,362 |
| 131,072 | 111,412 | 59,300 |
| 262,144 | 222,823 | 162,823 |

- With no limit.context, automatic compaction never starts; only the "too long" error triggers it. The adapter card's sample config sets no limit.
- The summary request resends the whole chat plus an instruction, so a kept prefix makes it cheap. With no kept prefix, 111,412 / 636 = 175 s of reading [E].
- Turn background summaries off on a one-chat engine: "compaction": {"background": false}.
- Timeouts: 5 minutes to the headers, 15 minutes between chunks. [S https://opencode.ai/docs/providers/] A full 131,072-token read takes 131,072 / 636 = 206 s [E], but a queued request can pass 300 s.

## Version

The adapter was trained and tested on OpenCode 2.2.7, with subagents and question off. [S card] The base system prompt changed between 2.2.7 and 2.6.7 (755 to 1,092 characters before tool lines) [M]. For a fair adapter test use 2.2.7.

## Suggested config for 2.6.7 (not run by me)

{"model":"local/inkling","compaction":{"background":false},"providers":{"local":{"package":"@opencode/ai/providers/openai-compatible","settings":{"baseURL":"http://127.0.0.1:PORT/v1","headerTimeout":false},"models":{"inkling":{"capabilities":{"tools":true,"input":["text"],"output":["text"]},"limit":{"context":131072,"output":16384}}}}}}

## Not found or not checked

- Whether SSE comment lines reset OpenCode's 15-minute chunk timer. Send headers early anyway.
- How often Inkling writes unsorted keys or broken JSON under OpenCode.
- Whether 2.6.7 lowers the adapter's quality.
- No OpenCode issue about Inkling was found; the GitHub search returned no usable answer, so this is not evidence of absence.
- The engine speeds are the given 636 and 72 tokens/s, not measured by me.
