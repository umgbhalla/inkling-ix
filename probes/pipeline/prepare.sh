#!/bin/bash
# Run under the cpu,mem lease from the linked worktree. No production builds.
set -euo pipefail
: "$IX_SCRATCH" "$IX_RUN"
cd "$(dirname "$0")/../.."
main=$(git worktree list --porcelain | sed -n '1s/^worktree //p')
test ! -e "$main/probes/.lease/gpu"
lab=$(cd "$1" && pwd -P)
case "$lab/" in
    "$PWD/"*|"$main/"*) echo "Use an empty external scratch folder"; exit 2 ;;
esac
test ! -e "$lab/build"
test -x "$main/engine/build-instruct/ix"
test -f "$main/engine/build-instruct/ix.metallib"
base="$HOME/models/Inkling-2-Mini-Instruct/model-00001-of-00001.safetensors"
inputs="$main-perf/p1-instruct-5085246/inputs"
long="${IX_LONG_INPUTS:?set IX_LONG_INPUTS to the folder with the long prompts}"
mkdir -p "$lab"/{adapter,inputs,raw,gold,rejected}
cp "$inputs"/{he{0..3},mt{121..130},eos,wrap}.ids "$lab/inputs/"
cp "$long"/s{0..11}.ids "$lab/inputs/"
pin=de258f0f3a5d298dfc1ea2e5fd876ac00308f71e
for f in adapter_config.json adapter_model.safetensors; do
    if [ ! -f "$lab/adapter/$f" ]; then
        curl --fail --location --retry 2 "https://huggingface.co/tarat122/inkling-selfspec-p1-draft/resolve/$pin/$f" \
             -o "$lab/adapter/$f"
    fi
done
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
taskpolicy -b nice -n 19 uv venv --python 3.13.5 "$lab/venv"
py="$lab/venv/bin/python"
taskpolicy -b nice -n 19 uv pip install --only-binary :all: --python "$py" numpy==2.5.5
taskpolicy -b nice -n 19 "$py" -B probes/pipeline/overlay.py "$base" "$lab/adapter" "$lab/overlay.safetensors"
taskpolicy -b nice -n 19 bash probes/pipeline/build.sh "$lab/build"
taskpolicy -b nice -n 19 "$py" -B probes/pipeline/pin.py "$lab"
"$py" -B probes/pipeline/test_results.py
