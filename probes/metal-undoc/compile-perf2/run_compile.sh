#!/bin/zsh
# Compile-only probes (no GPU runtime). Run from probes/metal-undoc.
set -u
rm -f compile-perf2/logs/*.log
for f in compile-perf2/*.metal; do
  base=$(basename "$f" .metal)
  if [[ "$base" == "33_preprocessor_macro_mpp" ]]; then
    continue
  fi
  python3 guard.py 30 taskpolicy -b nice -n 19 xcrun metal -std=metal4.0 -S -c "$f" -o "compile-perf2/air/${base}.air" 2>&1 \
    | tee "compile-perf2/logs/${base}.log" >/dev/null
done
for flag in 1 0; do
  name="33_preprocessor_macro_mpp_D${flag}"
  python3 guard.py 30 taskpolicy -b nice -n 19 xcrun metal -std=metal4.0 -DSELECT_RELAXED=$flag -S -c \
    compile-perf2/33_preprocessor_macro_mpp.metal -o "compile-perf2/air/${name}.air" 2>&1 \
    | tee "compile-perf2/logs/${name}.log" >/dev/null
done
# Optional deployment-target variant for cooperative epilogue symbols.
python3 guard.py 30 taskpolicy -b nice -n 19 xcrun metal -std=metal4.0 -mmacosx-version-min=26.2 -S -c \
  compile-perf2/01_epilogue_fused.metal -o compile-perf2/air/01_epilogue_fused_min26.2.air 2>&1 \
  | tee compile-perf2/logs/01_epilogue_fused_min26.2.log >/dev/null
echo "done"
