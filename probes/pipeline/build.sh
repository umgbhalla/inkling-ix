#!/bin/bash
# Invoke via ixprobe with cpu,mem. The output must be a separate scratch folder.
set -euo pipefail
: "$IX_SCRATCH" "$IX_RUN"
cd "$(dirname "$0")/../.."
primary=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
test ! -e "$primary/probes/.lease/gpu" || { echo "GPU lease held"; exit 3; }
mkdir -p "$1"
out=$(cd "$1" && pwd -P)
case "$out/" in
    "$PWD/"*|"$primary/"*) echo "Use external scratch for the probe"; exit 2 ;;
esac
# Keeping the extensions in the same compilation unit grants access to Engine's
# private methods. Both the engine tree and the stock Metal library are read-only.
probe=probes/pipeline
cat engine/Engine.swift "$probe"/State.swift > "$out/ControlEngine.swift"
cat "$out/ControlEngine.swift" "$probe"/{MixedVisit,EngineSweep}.swift > "$out/ProbeEngine.swift"
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/{Weights,Profile,Table,Draft,Drafter}.swift \
    "$out/ProbeEngine.swift" "$probe"/{Schedule,Study}.swift -o "$out/pipeline"
taskpolicy -b nice -n 19 swiftc -O -j 2 "$probe"/{Schedule,ScheduleTests}.swift -o "$out/test-schedule"
"$out/test-schedule"
control=$(mktemp -d "$IX_SCRATCH/control.XXXXXXXX")
python3 -B "$probe"/instrument.py "$control/main.swift"
taskpolicy -b nice -n 19 swiftc -O -j 2 engine/{Weights,Profile,Table,Draft,Drafter,Together}.swift \
    "$out/ControlEngine.swift" "$control/main.swift" -o "$out/control"
