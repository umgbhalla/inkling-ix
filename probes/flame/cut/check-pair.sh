#!/bin/bash
# Pair one additional schedule against the preceding stack. Invoke from the coordinator's idle window.
set -euo pipefail
cd "$(dirname "$0")/../../.."
v=$1
n=$2
base=plan
case "$v-$n" in
  team3_24-[678]) ;;
  down8-[678]) base=plan,team3_24 ;;
  down8-[2345]) ;;
  *) echo "usage: check-pair.sh team3_24 6..8 | down8 2..8" >&2; exit 2 ;;
esac
p=probes/flame/cut/build
python3 - "$n" "$p" <<'PY'
import sys
from pathlib import Path
n = int(sys.argv[1])
ids = Path("engine/tests/data/prompt.ids").read_text().split()[:1160+n]
assert len(ids) == 1160+n
(Path(sys.argv[2]) / f"ids{n}").write_text(" ".join(ids) + "\n")
PY
bash scripts/budget.sh
probes/harness/ixprobe "CS2-$v-$n" --repeat 2 --timeout 90 --lease gpu,mem -- \
  env CUT_READ=256 CUT_ON="$base" IX_LIB="$PWD/engine/build-instruct/ix.metallib" \
  "$p/cut" "$MODEL" "$p/ids$n" "$n" pair 8 0 1 "$base,$v"
