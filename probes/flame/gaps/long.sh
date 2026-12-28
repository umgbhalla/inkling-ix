#!/bin/bash
# The coordinator supplies the same prompt and model used by FL-11k-plain.
set -euo pipefail
cd "$(dirname "$0")/../../.."
p=probes/flame/gaps/build
mode=$1
prompt=$2
case "$mode" in
    long) : "${IX_DRAFTER:?set IX_DRAFTER to the drafter weights}" ;;
    long-plain) unset IX_DRAFTER ;;
    *) echo 'usage: long.sh long|long-plain PROMPT' >&2; exit 2 ;;
esac
: "${MODEL:?set MODEL to the Instruct weights}"
gold=$(mktemp "$p/stock.XXXXXX")
trap 'rm -f "$gold"' EXIT
python3 -B - "$prompt" "$gold" <<'PY'
import re
import sys
from pathlib import Path

assert len(Path(sys.argv[1]).read_text().split()) == 10000
source = Path("probes/results/clean/FL-11k-plain/run-1.out")
ids, = re.findall(r"^\d+(?: \d+)+$", source.read_text(), re.M)
assert len(ids.split()) == 48
Path(sys.argv[2]).write_text(ids + "\n")
PY
bash scripts/budget.sh
probes/harness/ixprobe "FL-gaps-$mode" --repeat 1 --timeout 180 --lease gpu,mem -- \
    env IX_REST=3 "$p/gap" "$mode" "$MODEL" "$PWD/engine/build-instruct/ix.metallib" "$prompt" "$gold"
