#!/bin/bash
# The flame graph of one step of Instruct: plain at position 57, a check of 4 or of 8 at position 1,160.
#   probes/flame/cut/final.sh plain|check4|check8      writes probes/flame/out/final-STEP.{csv,svg,txt}
# Build first: engine/build.sh engine/build-instruct, then probes/flame/cut/build.sh. MODEL names another checkpoint.
# REPS: pairs per kernel, even. PER: kernels per burst. Lower them if a burst says that its GPU budget is exceeded.
# After a dirty burst run the same line again. It keeps every clean burst that is newer than the build.
# CPU_LOAD=ok also takes runs whose only flaw is a busy CPU. Say so next to the numbers.
set -euo pipefail
cd "$(dirname "$0")/../../.."
case "${1:-}" in
  plain)  width=1 pos=57   reps=8 per=6 ;;
  check4) width=4 pos=1160 reps=4 per=4 ;;
  check8) width=8 pos=1160 reps=4 per=3 ;;
  *) echo "usage: final.sh plain|check4|check8" >&2; exit 2 ;;
esac
step=$1 reps=${REPS:-$reps} per=${PER:-$per}
model=${MODEL:-$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors}
loaded=""; [ "${CPU_LOAD:-}" = ok ] && loaded='| clean=0 reasons= *other_cpu=[0-9.]+%$'
lib=$PWD/engine/build-instruct/ix.metallib cut=probes/flame/cut/build/cut out=probes/flame/cut/build/final-$step
[ -s "$model" ] || { echo "no model at $model, set MODEL" >&2; exit 2; }
older() { local built=$1 f; shift; for f; do if [ ! -e "$built" ] || [ "$f" -nt "$built" ]; then return 0; fi; done; return 1; }
if older "$lib" engine/kernels/*; then echo "build engine/build-instruct first" >&2; exit 2; fi
if older "$cut" engine/{Engine,Weights,Profile,Table,Draft,Drafter}.swift probes/flame/cut/{build.sh,variants.py,Cut.swift,main.swift}; then
  echo "run probes/flame/cut/build.sh first" >&2; exit 2
fi
mkdir -p "$out"
tr -s ' \n' '\n\n' <engine/tests/data/prompt.ids | head -n $((pos + width)) >"$out/ids"
[ "$(wc -l <"$out/ids")" -eq $((pos + width)) ] || { echo "the text is too short" >&2; exit 1; }

clean() {  # both runs of a burst are there, clean and newer than the build
  local k meta
  for k in 1 2; do
    meta=probes/results/clean/$1/run-$k.meta
    [ "$meta" -nt "$cut" ] && [ "$meta" -nt "$lib" ] && rg -q " clean=1 $loaded" "$meta" || return 1
  done
}
burst() {  # ID, then what cut does
  local id=$1; shift
  if clean "$id"; then echo "kept  $id"; return; fi
  bash scripts/budget.sh
  probes/harness/ixprobe "$id" --repeat 2 --timeout 90 --lease gpu,mem -- \
    env CUT_READ=256 CUT_ONLY="${keys:-}" IX_LIB="$lib" "$cut" "$model" "$out/ids" "$width" "$@" ||
    { tail -n 3 "probes/results/clean/$id/run-1.out" >&2; exit 1; }
}

list=probes/results/clean/flame-final-$step-list
burst "flame-final-$step-list" list
clean "flame-final-$step-list" || { echo "the listing is dirty, run again" >&2; exit 1; }
# The full fallback of the head has an empty grid.
keys=$(awk 'NF == 3 && $1 ~ /^[0-9]+$/ && $2 != "head_full_fallback" && !seen[$2]++ {printf "%s%s", comma, $2; comma = ","}' "$list/run-1.out")
count=$(tr ',' '\n' <<<"$keys" | wc -l) parts=$(((count + per - 1) / per)) bad="" runs=()
for ((i = 0; i < parts; i++)); do
  id=flame-final-$step-leave-$reps-$per-$i
  burst "$id" leave "$reps" "$i" "$parts"
  clean "$id" || bad="$bad $id"
  runs+=("probes/results/clean/$id/run-1.out" "probes/results/clean/$id/run-2.out")
done
[ -z "$bad" ] || { echo "dirty, run again:$bad" >&2; exit 1; }

total=$(awk '/^FULL/ {split($2, a, "="); sum += a[2]; n++} END {printf "%.3f", sum / n}' "$list"/run-[12].out)
python3 probes/flame/bytes/ledger.py --model "$model" --step "$step" --pos "$pos" --trace "$list/run-1.out" --out "$out"
python3 probes/flame/cut/flame.py "$list/run-1.out" "$out/bytes.csv" "$step" "$pos" "$total" "probes/flame/out/final-$step" "${runs[@]}"
