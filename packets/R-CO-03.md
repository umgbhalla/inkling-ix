```text
id:         R-CO-03
level:      L4
module:     ix-hwmodel / ix-apple-private
status:     partial
owner:      coordinator (co-execution/TDP web+local research)
depends:    —
produces:   probes/results/CO-TDP.md + TDP-*.txt
acceptance: findings tagged [M]/[S]/[E]; status updated in spec/13
branch:     —
```

# GAP-CO-03 — findings

Status: **partial**. Details: `probes/results/CO-TDP.md`.

Local 10 s all-three: GPU rail 83.2 W, CPU 8.6 W, ANE 2.2 W, DRAM 1.4 W (~95 W); GPU 14.99 TFLOPS (−4.0%), SME 8.40 (−0.4%), ANE 10.64; solo GPU 77.5 W (15.61 TFLOPS), ANE 2.0 W (9.51 TFLOPS), SME 7.6 W CPU (8.43 TFLOPS). Clean 30 s AC GPU MMA 15.56 TFLOPS stable. Web TDP: M4 Max 16" CPU 50 W PL1/57 W PL2, GPU 75 W TDP, 140 W adapter, system ~144 W peak/~120 W sustained, 14" throttles 10–20%; Anemll M6 ANE slows 30–45% after ~4 min heat while GPU does not; coupling follows DRAM not power/clock.
10 s burst is not a thermal soak; 10+ min all-unit run and battery/display states still open.
