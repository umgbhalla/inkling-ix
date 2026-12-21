```text
id:         R-PERF-02
level:      L4
module:     ix-hwmodel / ix-apple-private
status:     partial
owner:      coordinator (co-execution/TDP web+local research)
depends:    —
produces:   probes/results/CO-TDP.md + TDP-*.txt
acceptance: findings tagged [M]/[S]/[E]; status updated in spec/13
branch:     —
```

# GAP-PERF-02 — findings

Status: **partial**. Details: `probes/results/CO-TDP.md`.

AC-only: clean 30 s sustained GPU half-MMA 15.56 TFLOPS stable (p10 15.55, p90 15.57); 10 s all-three ~95 W SoC rails, GPU 14.99 TFLOPS (−4.0%); no throttling observed. TDP context sourced: M4 Max 16" 50 W CPU PL1 / 57 W PL2, 75 W GPU TDP, 140 W adapter, ~144 W peak → ~120 W sustained system, 14" throttles 10–20%, Low Power caps GPU ~33% / CPU ~80%.
Still open: battery/unplugged and display-on 10-minute thermal soak; ANE ~4 min heat slowdown (seen on M6) not measured on this M4 Max.
