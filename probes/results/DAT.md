# GAP-DAT-01 / GAP-DAT-03 — accuracy corpus and licence table

Date: 2026-12-21. Tags [S] from HF/GitHub API/cards read today, [M] checked locally, [E] proposal/estimate. Note: `probes/results/DAT-02.md` already exists (written by another agent) and is referenced by `packets/R-DAT-02.md`; not modified here.

## GAP-DAT-01 — Fixed corpus and prompt set for Base accuracy (PPL, KL, top-1)

Status: closed (pinned dataset card); caveat: local bytes were not downloaded/re-hashed, so pinned hashes are upstream LFS SHA-256 metadata [S], not independent [M] verification.

### Primary corpus (upstream pin)
- **FineWeb `sample/10BT`** (HuggingFaceFW/fineweb): repo revision `9bb295ddab0e05d785b879661af7260fed5140fc` [S HF API], license **ODC-By 1.0** [S HF API], lastModified 2025-07-11.
  - First shard `sample/10BT/000_00000.parquet`: 2,147,292,183 bytes; LFS sha256 `6b552ea48424648dc86d00df276f93fdfc55e9ad342ce3e4affc23a3a370792b` [S HF tree API].
  - Optional second shard `001_00000.parquet`: 2,146,714,409 bytes; sha256 `6e08e6b25ed415c734c2b7e071afd6e62536f418afba0028c77c225218229c08` [S].
- **Held-out prose check: WikiText-103-raw-v1** (Salesforce/wikitext): repo revision `b08601e04326c79dfdd32d625aee71d232d685c3` [S HF API], license `cc-by-sa-3.0` + `gfdl` [S]. `wikitext-103-raw-v1/validation-00000-of-00001.parquet`: 657,209 bytes, LFS sha256 `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` [S]; test parquet 732,610 bytes sha256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` [S]. Completion context (no prompt text), public benchmark commonly used for Base PPL.

### Prompt/selection procedure (proposal [E] + plan constraints [S])
- Tokenizer pinned to model repo `thinkingmachines/Inkling-2-Mini-Base` revision `b733a3f3232b24bf3f8015d80ca16705d972d40a` [S HF API] (or its `tokenizer.json` hash; BOS/special-token rules to be finalized by GAP-MOD-04).
- **FineWeb slice A (primary accuracy/prompt set):** take the first 400 documents in shard `000_00000` (deterministic parquet row order, no filtering beyond non-empty text), tokenize with pinned tokenizer, record doc IDs + tokenizer hash + manifest sha256. Score full documents truncated to 2048 tokens (stride equal to length, non-overlapping) for PPL/KL/top-1 versus official/base reference; also include the PLAN_FINAL variant "first 33 tokens after BOS" for a low-cost 400-doc prompt set (13,233 tokens noted in plan [S PLAN_FINAL:682]) — pick and freeze one truncation rule in `data/manifest.json` before comparisons (D9 still open).
- **FineWeb slice B (1M-token KL/top-1 gate):** first 1,000,000 tokens from the same deterministic stream (concatenate docs with BOS, or per-doc reset — record choice); compute mean KL(C ‖ FAST), top-1 agreement, PPL. Plan gate: mean KL < 5e-3 nats/token and top-1 ≥ 98.5% [S PLAN_FINAL:584].
- **WikiText validation:** full validation split tokenized with same tokenizer, non-overlapping 512/2048-token windows; report PPL and top-1 (OOD prose check; license share-alike only affects redistribution of text, not storing hashes/predictions).
- **Prompt set for qualitative/interp checks:** first 64 documents from WikiText validation, deterministic prefix up to 256 tokens each (plus 8 long docs for 1K/8K continuation later), stored as `(doc_id, byte_offset, token_count)` list not raw text; raw text re-fetched by octet range from pinned parquet/source. Evaluation outputs record manifest hashes (dataset revision + LFS sha256 + row-range/tokenizer sha).
- **Local status:** no dataset bytes downloaded; hashes above are HF API LFS oids/sizes [S], not re-measured [unverified locally]. This card meets "dataset card" done criterion; download + hash check is a one-command follow-up in `ix-bench`.

## GAP-DAT-03 — Licence table

Status: closed (table with sources; repo-level hygiene notes included).

### Models, code, tools, libraries
| Component | Licence [S] | Source / pin | Notes |
|---|---|---|---|
| Inkling-2-Mini-Base model | Apache-2.0 | HF API `thinkingmachines/Inkling-2-Mini-Base` sha `b733a3f3232b24bf3f8015d80ca16705d972d40a` | cardData license apache-2.0 |
| Vendored SGLang reference (`refsrc/`) | Apache-2.0 | `refsrc/README.md` states vendored from sgl-project/sglang PR #51926 @ `ffc106df9d1c59cc5e950f26fb728d363344e635`; upstream repo license Apache-2.0 [gh API] | includes `inkling2.py`, `inkling2_loop.py`, `inkling2_attn.py`, `inkling2_moe.py`, `dspark.py`, `Inkling-2-Mini.mdx` (mdx license not separately verified — docs likely vendor text under same repo) [S/unverified mdx] |
| This repo (`inkling-ix`) | **no root LICENSE file** [M] | `ls LICENSE*` none | hygiene: add licence before redistribution; vendored code remains Apache-2.0 |
| FloatLib | MIT | `lean-dojo/FloatLib` | [S repo API + LICENSE] |
| TorchLean | MIT | `lean-dojo/TorchLean` | [S] |
| TensorLean | Apache-2.0 | `TensorLean/TensorLean` | [S] |
| VeriTile | MIT | `VeriInfra-Lab/VeriTile` | [S] |
| Anneal / cargo-anneal | `BSD-2-Clause OR Apache-2.0 OR MIT` | `google/anneal` `trusted/cargo-anneal/Cargo.toml:17` | [S] |
| mbx | MIT | `jdx/mr-boxington` | [S] |
| Verus | MIT | `verus-lang/verus` | [S] |
| Kani | Apache-2.0 | `model-checking/kani` | [S] |
| Aeneas / Charon | Apache-2.0 (both) | `AeneasVerif/aeneas`, `AeneasVerif/charon` | [S] |
| Creusot | LGPL-2.1 | `creusot-rs/creusot` | [S] |
| objc2-metal 0.3.2 | `Zlib OR Apache-2.0 OR MIT` | crates.io / `madsmtm/objc2` | [S] |
| lm-evaluation-harness | MIT | `EleutherAI/lm-evaluation-harness` @ `2b2c5eab4806f2f54d4131289a6eadb01eb50d69` | [S gh API] |

### Dataset candidates (HF metadata checked 2026-12-21)
| Dataset | Rev / licence [S] | Use |
|---|---|---|
| HuggingFaceFW/fineweb | `9bb295dd...`; ODC-By 1.0 | primary PPL/KL/top-1 corpus |
| HuggingFaceFW/fineweb-edu | `87f09149...`; ODC-By 1.0 | optional filtered alternative |
| Salesforce/wikitext (wikitext-103-raw-v1) | `b08601e0...`; `cc-by-sa-3.0` + `gfdl` | held-out prose PPL |
| allenai/c4 | `1588ec45...`; ODC-By | fallback corpus |
| cais/mmlu | `c30699e8...`; MIT | few-shot eval (optional/primary) |
| openai/gsm8k | `740312ad...`; MIT | 5-shot arithmetic eval |
| allenai/ai2_arc | `210d026f...`; CC-BY-SA-4.0 | ARC-Easy/Challenge eval |
| google/boolq | `35b264d0...`; CC-BY-SA-3.0 | yes/no eval |
| Rowan/hellaswag | `218ec52e...`; HF card no license tag; HF README says MIT, upstream GitHub `rowanz/hellaswag` API blocked (451 DMCA) | flag: confirm upstream licence before redistribution; internal eval only [S] |
| ybisk/piqa | `2e8ac2df...`; license unknown | flag: do not redistribute; replace or document risk |
| allenai/winogrande | `01e74176...`; HF card none; upstream `allenai/Winogrande` Apache-2.0 | optional eval |
| tau/commonsense_qa | `94630fe3...`; MIT | optional eval |
| openai/openai_humaneval | `7dce6050...`; MIT | code diagnostic (not Base capability gate) |
| google-research-datasets/mbpp | `4bb6404f...`; CC-BY-4.0 | code PPL / diagnostic |
| EleutherAI/lambada_openai | `900124bf...`; MIT | language modeling eval |
| baber/piqa (lm-eval yaml reference) | no licence tag | same PIQA concern |

Principle: do not redistribute dataset text inside repo; store hashes, revision SHAs and doc IDs only; internal evaluation under each licence's attribution/non-commercial/share-alike terms is compatible with repo practice [E, not legal advice].
