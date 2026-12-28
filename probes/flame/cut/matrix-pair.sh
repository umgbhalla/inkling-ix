#!/bin/bash
# Measure changed arithmetic explicitly. Each arm starts from the same stock prefix.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/cut/build/matrix
pos=$1
n=$2
case "$pos-$n" in
    26-[148]|1160-[148]) ;;
    *) echo "usage: matrix-pair.sh 26|1160 1|4|8" >&2; exit 2 ;;
esac
python3 - "$pos" "$n" "$p" <<'PY'
from pathlib import Path
import sys
pos, n = map(int, sys.argv[1:3])
ids = Path("engine/tests/data/prompt.ids").read_text().split()[:pos+n]
assert len(ids) == pos+n
(Path(sys.argv[3]) / f"ids{pos}-{n}").write_text(" ".join(ids) + "\n")
PY
base=plan,team3_24,down8
reps=8
if [ "$n" = 1 ]; then reps=20; fi
bash scripts/budget.sh
probes/harness/ixprobe "CS2-matrix-$pos-$n" --repeat 2 --timeout 90 --lease gpu,mem -- \
    env CUT_READ=256 CUT_ON="$base" IX_LIB="$PWD/$p/ix.metallib" \
    "$p/cut" "$MODEL" "$p/ids$pos-$n" "$n" matrix "$reps" 0 1 "$base,matrix"
