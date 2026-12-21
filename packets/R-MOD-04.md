```text
id:         R-MOD-04
level:      L0
module:     ix-tokenizer
status:     partial
owner:      research-swarm
depends:    —
produces:   Tokenizer/BOS/special-token parity report (HF vs tiktoken vs tml-renderers)
acceptance: findings+evidence in probes/results/MOD-04.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-04
```

## Findings

Byte-level BPE; 199,998 base +60 added ids (199,998..200,057); vocab padded 201,024; no BOS token/add_bos_token, encode default no BOS; eos 199,999 pad 199,998. tml vs tiktoken 0 mismatches over 231 samples/394,593 chars incl 100 FineWeb docs; HF matches on ordinary text but atomizes literal special-token strings (3 mismatches). tml ids 200020/200023/200043 differ in name from HF unused_* labels [M]. SGLang chat path uses tml renderer; raw completions path unfinished.

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-04.md`.
