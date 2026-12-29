#!/bin/bash
# DFLASH2 is the RedHatAI file (faster) or the incoai file. The table in OUT_DIR is fitted to it, so use one OUT_DIR per drafter.
# Everything Inkling-2-Mini (Instruct) needs, in its own folder. About 3 minutes and 3.5 GB [E]. Needs uv.
#   engine/setup_instruct.sh MODEL_DIR DFLASH2.safetensors [OUT_DIR]      OUT_DIR: default engine/build-instruct
set -euo pipefail
[ $# -ge 2 ] || { sed -n 2,4p "$0"; exit 2; }
here="$(cd "$(dirname "$0")" && pwd)"; model="$1"; weights="$1/model-00001-of-00001.safetensors"; drafter="$2"; out="${3:-$here/build-instruct}"
bash "$here/build.sh" "$out"
out="$(cd "$out" && pwd)"; tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
py() { taskpolicy -b nice -n 19 uv run -q --with numpy python "$@"; }
py "$here/build_head.py" "$weights" "$out/head_table"
"$out/ix" first "$weights" - "$out/first"  # 6 seconds, 3.4 GB
taskpolicy -b nice -n 19 python3 "$here/build_packed.py" "$weights" "$out/packed"
taskpolicy -b nice -n 19 python3 "$here/build_packed.py" --lanes "$weights" "$out/lanes"

# The drafter's shortlist table: a rough one first, then one fitted to the drafter's own hidden states on three texts:
# two of ours and an answer that the model writes now.
py "$here/build_drafter.py" --out "$out/draft_head.bin" "$model"
data="$here/tests/data"
{ cat "$data/chat.ids"; echo; "$out/ix" generate "$weights" "$data/chat.ids" 1000; } >"$tmp/answer.ids"
for t in "$data/wrap.ids" "$data/prompt.ids" "$tmp/answer.ids"; do
  IX_DRAFTER="$drafter" "$out/ix" draft "$weights" "$t" "$tmp/$(basename "$t" .ids)"
done
py "$here/build_drafter.py" --out "$out/draft_head.bin" "$model" "$tmp"/*.hidden
