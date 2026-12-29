#!/bin/bash
# The check of an engine build before a merge. All GPU work through ixprobe.
# Core, always: the recorded 128 tokens, the state in steps of 1, 8, 256 and 512, and the neural drafter against plain.
# EXTRA adds what the change touches, comma separated, or all:
#   chunks   every step size (expert planner, chunk code)     far      4,865 tokens (attention)
#   lanes    three texts at once                              copy     copy drafting
#   kernels  matrix kernels, expert planners               exact    the mode IX_EXACT=1
#   scripts/gate.sh MODEL.safetensors [BUILD_DIR] [DFLASH2.safetensors]      BUILD_DIR holds ix and ix.metallib, default engine/build
# With the third argument it also checks the neural drafter. For Instruct: BUILD_DIR engine/build-instruct.
# REST=12 waits that many seconds before each run, so that the Mac stays cool.
# It does not build. Run engine/build.sh first, or pass a private copy so that other agents' runs are not disturbed.
set -u
wants() { case ",${EXTRA:-}," in *,all,*|*,"$1",*) return 0;; esac; echo "skip  $1"; return 1; }
cd "$(dirname "$0")/.." || exit 2
[ $# -ge 1 ] || { echo "usage: scripts/gate.sh MODEL.safetensors [BUILD_DIR] [DFLASH2.safetensors]"; exit 2; }
MODEL="$1"; BUILD="$(cd "${2:-engine/build}" && pwd)" || exit 2; DATA="$PWD/engine/tests/data"
EXPECTED="$DATA/short.expected"; case "$MODEL" in *Instruct*) EXPECTED="$DATA/short.instruct.expected";; esac
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT; bad=0

run() {  # run ENV=VALUE... -- command: one leased run, its output on stdout
  sleep "${REST:-0}"
  local id="gate-$$" ; local -a env=()
  while [ "$1" != "--" ]; do env+=("$1"); shift; done; shift
  env "${env[@]:-X=1}" probes/harness/ixprobe "$id" --lease gpu --repeat 1 --timeout 90 --max-wait 1800 -- "$@" >"$TMP/log" 2>&1 || cat "$TMP/log" >&2
  cat "probes/results/clean/$id"/run-*.out; rm -rf "probes/results/clean/$id"
}
ids() { rg '^\d+( \d+){50}' | head -1; }
say() { if [ "$1" = 0 ]; then echo "ok    $2"; else echo "FAIL  $2"; bad=1; fi; }

# Base was recorded in the exact mode only.
exactly=1; case "$MODEL" in *Instruct*) exactly=0;; esac
run IX_EXACT=$exactly -- "$BUILD/ix" generate "$MODEL" "$DATA/short.ids" 128 >"$TMP/short"
[ "$(ids <"$TMP/short")" = "$(cat "$EXPECTED")" ]; say $? "128 tokens as recorded, $(rg -o '[\d.]+ tok/s' "$TMP/short" | head -1)"
if [ $exactly = 0 ] && wants exact; then
run IX_EXACT=1 -- "$BUILD/ix" generate "$MODEL" "$DATA/short.ids" 128 >"$TMP/exact"
[ "$(ids <"$TMP/exact")" = "$(cat "$DATA/short.instruct.exact.expected")" ]; say $? "128 tokens as recorded, prompt read in the exact order"
fi

# Longer than the ring of 1,536 rows, so that local attention wraps. 1,700 = 3 * 512 + 164.
for f in wrap prompt; do cat "$DATA/$f.ids"; echo; done | tr -s '\n' ' ' | cut -d' ' -f1-1700 >"$TMP/long"
steps="1 8 256 512"; wants chunks && steps="1 2 5 8 9 29 256 512"
for c in $steps; do
  run IX_CHUNK=$c -- "$BUILD/ix" state "$MODEL" "$TMP/long" "$TMP/state.$c" >/dev/null
  [ "$c" = 1 ] || { [ -s "$TMP/state.1" ] && cmp -s "$TMP/state.1" "$TMP/state.$c"; say $? "state after 1,700 tokens: steps of 1 and $c"; rm -f "$TMP/state.$c"; }
done

# The table of layer 0 against the projections themselves, in a build folder without the table.
if [ -d "$BUILD/first" ]; then
  mkdir "$TMP/bare"; for f in "$BUILD"/*; do [ "${f##*/}" = first ] || ln -s "$f" "$TMP/bare/"; done
  for c in 1 512; do run IX_CHUNK=$c -- "$TMP/bare/ix" state "$MODEL" "$TMP/long" "$TMP/bare.$c" >/dev/null; done
  [ -s "$TMP/bare.1" ] && cmp -s "$TMP/state.1" "$TMP/bare.1" && cmp -s "$TMP/state.1" "$TMP/bare.512"; say $? "state with and without the table of layer 0"
  rm -f "$TMP"/bare.*
fi

if wants far; then
# Past 4,096 positions global attention works in blocks. 4,865 = 9 * 512 + 257 = 19 * 256 + 1: the 256 run ends on one token.
for f in wrap prompt wrap prompt; do cat "$DATA/$f.ids"; echo; done | tr -s '\n' ' ' | cut -d' ' -f1-4865 >"$TMP/far"
for c in 512 256 61; do run IX_CHUNK=$c -- "$BUILD/ix" state "$MODEL" "$TMP/far" "$TMP/far.$c" >/dev/null; done
[ -s "$TMP/far.61" ] && cmp -s "$TMP/far.61" "$TMP/far.512" && cmp -s "$TMP/far.61" "$TMP/far.256"; say $? "state after 4,865 tokens: steps of 512, 256 and 61"
rm -f "$TMP"/far.*
fi

if wants copy; then
for d in 1 0; do run IX_DRAFT=$d -- "$BUILD/ix" generate "$MODEL" "$DATA/prompt.ids" 300 >"$TMP/draft.$d"; done
[ -n "$(ids <"$TMP/draft.0")" ] && [ "$(ids <"$TMP/draft.0")" = "$(ids <"$TMP/draft.1")" ]; say $? "300 tokens with and without copy drafting"
fi

# The neural drafter on a chat question.
if [ -n "${3:-}" ]; then
  run IX_DRAFT=0 -- "$BUILD/ix" generate "$MODEL" "$DATA/chat.ids" 300 >"$TMP/plain"
  run IX_DRAFTER="$3" -- "$BUILD/ix" generate "$MODEL" "$DATA/chat.ids" 300 >"$TMP/neural"
  [ -n "$(ids <"$TMP/plain")" ] && [ "$(ids <"$TMP/plain")" = "$(ids <"$TMP/neural")" ] && rg -q 'neural steps' "$TMP/neural"
  say $? "300 tokens with and without the neural drafter, $(rg -o '[\d.]+ tok/s' "$TMP/plain" | head -1) and $(rg -o '[\d.]+ tok/s' "$TMP/neural" | head -1)"
fi

if wants lanes; then
# Several texts at once, on two places, so that the third text takes over a used one.
printf '%s\n' "$DATA/short.ids" "$TMP/long" "$DATA/prompt.ids" >"$TMP/list"
while read -r t; do run IX_DRAFT=0 -- "$BUILD/ix" generate "$MODEL" "$t" 64 </dev/null | rg '^\d+( \d+){50}'; done <"$TMP/list" >"$TMP/alone"
run IX_LANES=2 -- "$BUILD/ix" together "$MODEL" "$TMP/list" 64 | rg '^\d+( \d+){50}' >"$TMP/together"
[ "$(wc -l <"$TMP/alone")" -eq 3 ] && cmp -s "$TMP/alone" "$TMP/together"; say $? "three texts written together, each as if alone"
fi

if wants kernels; then
(cd probes/chunk-mm && taskpolicy -b nice -n 19 swiftc -O -j 2 verify.swift -o "$TMP/verify" 2>"$TMP/swift.log") || cat "$TMP/swift.log"
run X=1 -- "$TMP/verify" "$BUILD/ix.metallib" >"$TMP/v"; rg -q '\b0 mismatches' "$TMP/v"; say $? "kernels against scalar sums: $(tail -1 "$TMP/v")"
(cd probes/chunk-mm && taskpolicy -b nice -n 19 swiftc -O -j 2 plan.swift -o "$TMP/plan" 2>"$TMP/swift.log") || cat "$TMP/swift.log"
run X=1 -- "$TMP/plan" "$BUILD/ix.metallib" >"$TMP/p"; rg -q ' 0 failures' "$TMP/p"; say $? "expert planners against a plan made on the CPU: $(tail -1 "$TMP/p")"
fi
exit $bad
