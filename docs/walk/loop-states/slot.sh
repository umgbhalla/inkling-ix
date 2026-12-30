#!/bin/zsh
# Run one reference job with at most 4 running at once (shared lock slots), on E-cores.
# usage: slot.sh <tag> <cmd...>   -> log in $RUNS/<tag>.log ; skips if $RUNS/<tag>.done exists (shared, sequential reuse)
RUNS=${RUNS:-/Users/umang/.claude/jobs/4e80c85d/tmp/runs}; SLOTS=${SLOTS:-/Users/umang/.claude/jobs/4e80c85d/tmp/slots}; tag=$1; shift
mkdir -p $RUNS $SLOTS
[[ -f $RUNS/$tag.done ]] && { echo "reuse $tag"; exit 0; }
while true; do
  for i in 0 1 2 3; do
    if mkdir $SLOTS/s$i 2>/dev/null; then
      echo "$tag pid $$" > $SLOTS/s$i/owner
      trap "rm -rf $SLOTS/s$i" EXIT
      VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=2 taskpolicy -b nice -n 19 "$@" > $RUNS/$tag.log 2>&1; rc=$?
      [[ $rc == 0 ]] && touch $RUNS/$tag.done
      echo "$tag exit $rc (slot $i)"; exit $rc
    fi
  done
  sleep 5
done
