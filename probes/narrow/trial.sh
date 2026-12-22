#!/bin/bash
# One manual trial. Run each invocation from the linked packet checkout.
set -euo pipefail
cd "$(dirname "$0")/../.."
test "$#" -ge 4 || {
    echo "trial.sh LAB DATA TAG build|pin|scale|screen|profile|ab|layers [PROMPT WIDTHS ROUND REPS [ARM ...]]" >&2
    exit 2
}
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
lab=$(cd "$1" && pwd -P)
data=$(cd "$2" && pwd -P)
tag="ixnv-$3"
mode=${4:?mode}
[[ "$tag" =~ ^ixnv-[a-z0-9-]+$ ]] || exit 2
case "$lab/" in "$PWD/"*|"$main/"*) exit 2;; esac
shift 4
export WEIGHTS=${WEIGHTS:-"$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"}
export IX_RH=${IX_RH:-"$HOME/models/Inkling-2-Mini-DFlash2-RedHat/model.safetensors"}
export IX_ROUGH=${IX_ROUGH:-"$main-REDHAT/engine/build-redhat/draft_head.bin"}
guard=${IX_GUARD:-"$main-PIPELINE/probes/pipeline/guard.py"}
test -f "$guard"
mkdir -p "$lab"/{build,raw,rejected}
scratch="probes/results/clean/$tag"
dest="$lab/raw/$tag"
test ! -e "$scratch" && test ! -e "$dest.meta" && test ! -e "$lab/rejected/$tag.meta" || exit 3
lease=cpu,mem
timeout=300
case "$mode" in
    build) cmd=(taskpolicy -b nice -n 19 bash probes/narrow/build.sh "$lab/build");;
    screen) cmd=(taskpolicy -b nice -n 19 bash probes/narrow/screen.sh "$lab/build");;
    pin) cmd=(taskpolicy -b nice -n 19 python3 -B probes/narrow/pin.py "$lab" "$data");;
    scale) cmd=(taskpolicy -b nice -n 19 "${PYTHON:-python3}" -B probes/narrow/scale_check.py);;
    ab|profile|layers)
        lease=cpu,gpu,mem
        timeout=70
        prompt=${1:?prompt}
        widths=${2:?widths}
        round=${3:?round}
        export IX_REPS=${4:?reps}
        shift 4
        [[ "$prompt" =~ ^he[0-3]$ && "$widths" =~ ^[2-8](,[2-8])*$ && "$round" =~ ^[0-9]+$ && "$IX_REPS" =~ ^[1-3]$ ]] || exit 2
        trochia claims | rg -q "^$(trochia whoami | cut -d' ' -f1)[[:space:]]+gpu-baton$"
        program="$lab/build/narrow"
        if [[ "$mode" == profile && "$widths" =~ [23] ]]; then program="$lab/build/screen/narrow-screen"; fi
        test -x "$program"
        cmd=("$program" "$WEIGHTS" "$lab/build" "$data/inputs/$prompt.ids" "$data/gold/$prompt.ids" "$widths" "$mode" "$round" "$@")
        ;;
    *) exit 2;;
esac
test ! -d "$main/probes/.lease/gpu"
bash scripts/budget.sh
status=0
probes/harness/ixprobe "$tag" --lease "$lease" --timeout "$timeout" --repeat 1 --max-wait 60 -- \
    python3 -B "$guard" "$dest.therm" "${cmd[@]}" || status=$?
if [[ $status != 0 ]]; then
    if test -f "$dest.therm"; then mv "$dest.therm" "$lab/rejected"; fi
    dest="$lab/rejected/$tag"
fi
if test -f "$scratch/run-1.out"; then cp "$scratch/run-1.out" "$dest.out"; fi
if test -f "$scratch/run-1.trace"; then awk '{print $1,$2,$3,$4}' "$scratch/run-1.trace" > "$dest.trace"; fi
if test -f "$scratch/run-1.meta"; then
    rg '^(probe=|pre_load=|wall_s=|on_ac=|leases=)' "$scratch/run-1.meta" > "$dest.meta"
    head -1 "$dest.meta"
fi
exit "$status"
