```text
id:         R-MOD-08
level:      L1
module:     ix-spec
status:     closed
owner:      research-swarm
depends:    —
produces:   transformers 5.27.1 ships built-in inkling2_loop; tiny CPU forward verified
acceptance: findings+evidence in probes/results/MOD-07-08.md; numbers tagged [M]/[S]/[E]/[unverified]
branch:     pk/R-MOD-08
```

## Findings

transformers 5.27.1 includes built-in transformers.models.inkling2_loop (config/modeling/modular), classes Inkling2LoopForConditionalGeneration/ForCausalLM; AutoConfig reads Base config without trust_remote_code; synthetic tiny config (3,083,032 params) CPU forward returned finite logits (2,5,120) [M]. Full Base load not run.

Evidence, URLs, exact measurements and remaining work: `probes/results/MOD-07-08.md`.
