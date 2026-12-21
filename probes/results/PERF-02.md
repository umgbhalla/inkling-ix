# PERF-02 — read-only thermal/power prerequisite check

Machine: Mac16,6 Apple M4 Max, macOS 26.5.2 (25F84) [M]. No stress run performed (coordinator requested
read-only recon only; GPU measurement was running elsewhere).

## Observed state [M]
- `pmset -g batt`: drawing from **AC Power**; `InternalBattery-0` 80%, `AC attached; not charging present: true`.
- `pmset -g`: `SleepDisabled 1`, `sleep 0` (sleep prevented by caffeinate), `displaysleep 10`,
  `powermode 0`, `standby 0`, `hibernatemode 3`, `powernap 0`, `womp 1`, `ttyskeepawake 1`, `tcpkeepalive 1`.
- `pmset -g assertions`: `PreventUserIdleSystemSleep 1` held by `caffeinate` (pid 22480, 300 s timeout;
  ~160 s remaining at check time), `ExternalMedia 1` (powerd), no `PreventUserIdleDisplaySleep` assertion.
  Note: caffeinate will expire; `SleepDisabled 1` is system-wide and remains.
- `pmset -g therm`: "No thermal warning level has been recorded; No performance warning level has been recorded;
  No CPU power status has been recorded."
- Displays (`system_profiler SPDisplaysDataType -detailLevel mini`): Apple M4 Max, 40 GPU cores, Metal 4;
  one display **EPSON PJ** 1920×1200 @60 Hz, Main Display Yes, Mirror Off, Online Yes, **Display Asleep: Yes**.
  No built-in display listed (external/clamshell state; verify with lid open if needed).

## What is needed for the later thermal/burst-vs-sustained probe
1. **Power source control:** currently AC-only; battery is at 80% and `not charging present: true`. To test
   battery vs AC, someone must physically unplug AC (or use a controlled power supply) — `pmset` alone cannot
   switch source. Record `pmset -g batt` at each run.
2. **Display on/off control:** display is currently asleep. For display-on runs, wake it and/or hold
   `caffeinate -d` (also prevents display sleep); for display-off runs, release display assertions and let
   `displaysleep` act, verifying via `system_profiler SPDisplaysDataType` (`Display Asleep`) and
   `pmset -g assertions` (no `PreventUserIdleDisplaySleep`). Note `sleep 0` currently prevents system sleep.
3. **Power/energy telemetry:** IOReport `Energy Model` (CPU/GPU/ANE/DRAM/GPU Energy) and `GPU Stats`
   (GPUPH/BSTGPUPH/GPU_SW states, GPU Active/Idle histograms) sample without sudo; `AMC Stats` needs root.
   `pmset -g therm` currently reports no recorded levels; consider `powermetrics` only with user-approved sudo
   if thermal pressure/clock residency is needed.
4. **Load protocol:** 10+ min sustained GPU/CPU/ANE load per condition (AC/battery × display on/off), with
   warm-up, periodic sampling of IOReport energy/clocks and `pmset -g therm`, plus cooldown between runs.
   Avoid concurrent heavy probes while the coordinator's GPU measurements are active.
5. **Session hygiene:** ensure `caffeinate` is either intentional or released; record `pmset -g assertions`
   before/after, and check whether `SleepDisabled 1` was set by the environment/user.

## Tags
- [M] pmset/system_profiler readings on this machine.
- [E] required probe protocol and controls.
