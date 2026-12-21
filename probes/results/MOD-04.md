# GAP-MOD-04 — tokenizer / BOS / special-token parity [M]

**Status: partial** (parity measured over 231 samples / 394,593 chars incl. 100 FineWeb docs, not 10K; SGLang raw-completions tokenization path not fully traced; gap criteria largely closed).

## Files fetched (scratch `/private/var/folders/p9/5sw8x15s1rgclx3788hckk3w0000gn/T/opencode/ix-rsrch/hf/`)
`config.json`, `hf_quant_config.json`, `generation_config.json`, `special_tokens_map.json`, `tokenizer_config.json`, `processor_config.json`, `tokenizer.json` (25 MB), `tiktoken/tokenizer.model` (3.2 MB), README.md.

## Facts [M] (from tokenizer files)
- Tokenizer is byte-level BPE (tokenizer.json `model.type = BPE`, pre-tokenizer = `Split` regex from tokenizer.json + `ByteLevel(add_prefix_space=False)`, decoder ByteLevel; normalizer null; `ignore_merges=true`; 199,998 base vocab ids 0..199,997; 424,413 merges).
- 60 added special tokens ids 199,998..200,057, all `special=true`, contiguous; no base vocab collision; total real vocab 200,058; padded model vocab 201,024.
- `bos_token` is **absent/null**; `tokenizer_config.json` has no `add_bos_token`/`add_eos_token`; `transformers.AutoTokenizer.from_pretrained` reports `bos_token=None`, `add_bos_token=False`, `add_eos_token=False`. `encode(text)` == `encode(text, add_special_tokens=False)` for tested text; **no BOS is prepended**.
- `eos_token = "<|endoftext|>"` id 199999; `pad_token = "<|unused|>"` id 199998. `special_tokens_map.json` has 15 `additional_special_tokens` + eos/pad.
- `generation_config.json`: `do_sample=true`, `temperature=1.0`, `eos_token_id=199999`, `pad_token_id=199998`.
- Padded ids 200058..201023 unused (model_vocab 201024 vs unpadded 200058). Base has no chat_template.

## HF vs tiktoken vs tml-renderers [M]
Built `tiktoken.Encoding` from `tiktoken/tokenizer.model` ranks 0..199,997 as mergeable ranks and ids 199,998..200,057 as specials, regex copied from tokenizer.json; compared with `tml_renderers.tokenizers.H200kBaseChatTokenizer` and `transformers.AutoTokenizer` (local files):
- tml vs tiktoken: **0 mismatches** across 231 chunks / 394,593 chars (100 FineWeb `sample-10BT` docs via datasets-server + chunks of `docs/research/PLAN_FINAL.md`, `spec/13-research-gaps.md`, `spec/refmath.md`, `docs/research/community-index.md`, plus Unicode/code/whitespace edge cases).
- tml vs HF: **3 mismatches**, all caused by literal special-token strings in input text (`<|endoftext|>`, `<|unused_200007|>`, and `<|end_message|>` inside community-index.md). HF `encode()` atomizes added-token strings into their special IDs; tml `encode_ordinary()` tokenizes them as ordinary bytes. On text without literal special-token strings HF == tml == tiktoken.
- `tml_renderers.H200kBaseChatTokenizer`: `bos_token` property returns `begin_of_text` (id 200028), `eos_token` `endoftext` (199999); `encode_ordinary` never inserts BOS; `encode_special(name)` maps names to ids.
- Name/id mismatch for 3 reserved ids: tml special list uses `content_audio_input`=200020, `audio`=200023, `audio_end`=200043; HF tokenizer.json/tokenizer.model content at those ids is `<|unused_200020|>`, `<|unused_200023|>`, `<|unused_200043|>`. SGLang explicitly treats those three tml names as `_UNUSED_SPECIALS["inkling2"]` (inkling_renderer.py:44-48,67-69). HF `tokenizer.encode("<|content_audio_input|>", add_special_tokens=False)` tokenizes as ordinary text, while tml `encode_special('content_audio_input')` returns 200020.

## SGLang request path [S]
- `srt/entrypoints/openai/chat_encoding.py:52-58` routes `Inkling2LoopForConditionalGeneration` to spec `inkling2`; chat messages are rendered by `tml_renderers` (`srt/parser/inkling_renderer.py:51-70,100-117`) rather than HF `apply_chat_template` (no template).
- `check_served_tokenizer` (`inkling_renderer.py:76-97`) checks served tokenizer's `encode(token, add_special_tokens=False)==[tml_id]` for special tokens and parity on probe text including `世界`, `naïve`, `👩‍🚀`, code/tabs. This validates HF tokenizer against H200kBaseChatTokenizer for ordinary text and special tokens; it does not test literal special-token strings in ordinary text.
- Served HF tokenizer and tml tokenizer agree on ordinary text and on special-token ids that SGLang uses; raw `/v1/completions` prompt tokenization path was not fully traced (tokenizer_manager fetch failed); HF there would atomize literal special-token strings whereas tml-renderer path uses `encode_ordinary`. Flag this as the only edge-case divergence found.

## What remains
- Trace raw completions path in SGLang tokenizer_manager (needs file fetch) and decide whether literal special-token strings in raw Base prompts must be escaped; optionally extend parity sample to 10K docs.
