# 06. Interpretability and debug

## Site model
Every value in refmath has a site id: (position, visit, stream ∈ {q,k,v,mlp,attn-out,mlp-out,...}, tensor).
Includes Goodfire quantities: block outputs v_i, attention-res weights α, RMS terms r, cross-loop weights β, keep κ, gain γ, layer outputs o_w, message m.
Also per-head attention patterns, router logits and chosen experts per pass, short-conv states.

## HookIR (intervention terms)
`capture(site)`, `set(site, value)`, `add(site, delta)`, `scale(site, s)`, `ablate(site, mean|zero|resample)`,
`patch(site, from_run)`, `sae_splice(site, encoder, decoder, clamp)`, `route_override(layer, pass, experts)`.
A term is compiled into a separate plan. Lean defines its meaning; H1–H5 hold.

## Overhead tiers
| Tier | Content | Target overhead |
|---|---|---|
| off | production plan | 0 (different plan) |
| monitor | streaming statistics only | < 5% [E] |
| capture | selected sites to SSD | bandwidth-bound by SSD |
| patch | interventions + cone recompute | cost model |

## Determinism contract
Same (manifest, seed, contract key = Mac model + macOS build + Metal compiler + PSO hashes) ⇒ bitwise same tokens and captures.
Boot fingerprint mismatch ⇒ bit-exact claims disabled until re-verified.

## Goodfire reproduction on Base
Source: https://www.goodfire.com/research/interpreting-inkling-2-mini (checkpoint not named by Goodfire; [E] likely Instruct or a pre-release: post dated Nov 20 2026, "early access to the weights of Inkling 2 Mini", Base released Dec 11 2026 [S https://thinkingmachines.ai/news/inkling-2-mini-base/]; Base results are new data).
- Decomposition x′ = Σ_w c_w with current-loop c_w = κ ⊙ α r o_w and previous-loop c_w = γ ⊙ β r^[t−1] o_w (+ c_ρ, measured).
- Layer-to-layer, block-to-block and loop-to-loop communication maps; "layers write to themselves / read from future layers".
- Logit lens, tuned lens, coda lens per visit and pass, plus the Jacobian lens (J-lens) that Goodfire Fig 9 also compares [S https://www.goodfire.com/research/interpreting-inkling-2-mini Fig 9, fn 3].

## Extensions enabled by this engine
- Causal tests of every correlational Goodfire claim (patch the message, ablate gain, swap passes).
- Pass-count ablation on Base (off-distribution, labelled).
- Expert routing across passes: does the same token pick the same experts in pass 1, 2, 3?
- Per-pass KV analysis: how different are pass 1/2/3 keys; when would sharing be safe?
- Base vs instruct weight and behaviour diffs.
- Cross-pass crosscoders, MoE transcoders, attribution graphs.
- Fixed-point / limit-cycle analysis of the loop core.

## Monitoring (always-on plan)
Per-visit activation norms, κ/γ histograms, router entropy + expert load, attention entropy, rounding-residual share s_ρ, NaN/Inf guards, range-theorem checks (D6 float intervals). Streamed to a ring on SSD; alerts on out-of-range.
