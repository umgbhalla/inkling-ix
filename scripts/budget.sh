#!/bin/bash
# Is the Mac fit for a heavy run? Prints heat, power, disk and memory. Exit 0: go. Exit 1: wait or clean up first.
#   scripts/budget.sh && probes/harness/ixprobe ...
set -u
cd "$(dirname "$0")/.." || exit 2
MIN_FREE_GB=100; MAX_PROJECT_GB=100; REST_PROJECT_GB=20; bad=0
say() { printf '%-5s %s\n' "$1" "$2"; [ "$1" = ok ] || bad=1; }

heat=$(osascript -l JavaScript -e 'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState')
[ "$heat" = 0 ] && say ok "heat: nominal" || say WAIT "heat: state $heat, 0 is nominal. Let it cool"

pmset -g batt | head -1 | rg -q "AC Power" && say ok "power: adapter" || say WAIT "power: on battery"

free=$(df -g . | awk 'NR==2 {print $4}')
[ "$free" -ge "$MIN_FREE_GB" ] && say ok "disk: $free GB free" || say CLEAN "disk: $free GB free, want $MIN_FREE_GB"

main=$(git worktree list --porcelain | head -1 | cut -d' ' -f2-)
used=$(du -sk "$main" "$main"-* 2>/dev/null | awk '{s+=$1} END {print int(s/1048576)}')
[ "$used" -le "$MAX_PROJECT_GB" ] && say ok "project: $used GB with all worktrees" || say CLEAN "project: $used GB, want at most $MAX_PROJECT_GB"
[ "$used" -le "$REST_PROJECT_GB" ] || echo "note  project: above $REST_PROJECT_GB GB. Fine during a search, clean up after it"

[ "$(sysctl -n kern.memorystatus_vm_pressure_level)" = 1 ] && say ok "memory: no pressure" || say WAIT "memory: macOS reports pressure"
exit $bad
