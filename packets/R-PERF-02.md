```text
id:         R-PERF-02
level:      L4
module:     ix-bench
status:     partial
owner:      —
depends:    R-PRV-02
produces:   Read-only battery/AC, pmset and display-state baseline for the thermal probe
acceptance: Sustained vs burst curves on battery and AC, display on/off [M]
branch:     pk/R-PERF-02
```

## Findings
- `pmset -g batt`: AC Power; InternalBattery-0 80%, AC attached; not charging present: true [M].
- `pmset -g`: SleepDisabled 1, sleep 0 (prevented by caffeinate pid 22480, 300 s assertion), displaysleep 10, powermode 0; no thermal warning/performance/CPU power status recorded [M].
- Display: external EPSON PJ 1920×1200 @60 Hz, Main Display Yes, Online Yes, Display Asleep: Yes; no built-in display listed (clamshell/external state) [M].
- Needed for later probe: physical AC unplug for battery runs, wake display/`caffeinate -d` for display-on vs release assertions for display-off, IOReport Energy Model/GPU Stats telemetry (no sudo; AMC Stats needs root), and 10+ min sustained load protocol with cooldown [M/E].
- Details: `probes/results/PERF-02.md`.
