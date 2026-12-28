#!/bin/bash
# Local attention team pair at a check position on main engine/: one candidate
# against stock, both orders, rest + one untimed stock warm step per pair.
#   MODEL=... PROMPT=... attention-pair.sh team-trim|team-top WIDTH POS
# WIDTH is 4 or 8; POS is 1200 or 9728; PROMPT must hold at least POS+WIDTH ids.
# Rest is 3 s at 1200 and 6 s at 9728 (the row-lab / prompt-lab convention).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
v=${1:-}
w=${2:-}
pos=${3:-}
case "$v" in team-trim|team-top) ;; *) echo "usage: attention-pair.sh team-trim|team-top 4|8 1200|9728" >&2; exit 2 ;; esac
case "$w" in 4|8) ;; *) echo "width must be 4 or 8" >&2; exit 2 ;; esac
case "$pos" in 1200|9728) ;; *) echo "position must be 1200 or 9728" >&2; exit 2 ;; esac
: "${MODEL:?set MODEL to the model safetensors path}"
: "${PROMPT:?set PROMPT to the prompt ids file}"
reps=${REPS:-8}
p=probes/megakernel/ix-metal/cut-check
mkdir -p "$p/build"
ids="$p/build/ids$((pos + w))"
python3 - "$PROMPT" "$ids" "$((pos + w))" <<'PY'
import sys
from pathlib import Path
ids = Path(sys.argv[1]).read_text().split()
n = int(sys.argv[3])
assert len(ids) >= n
Path(sys.argv[2]).write_text(" ".join(ids[:n]) + "\n")
PY
rest=$([ "$pos" -eq 9728 ] && echo 6 || echo 3)
bash scripts/budget.sh
probes/harness/ixprobe "FL-team-$v-$w-$pos" --repeat 2 --timeout 300 --lease gpu,mem -- \
  env CUT_READ=256 IX_REST="$rest" IX_LIB="$PWD/$p/build/ix.metallib" \
  "$PWD/$p/build/cut" "$MODEL" "$ids" "$w" pair "$reps" 0 1 "$v"
