"""Make disposable kernel copies for cut-check from main engine/kernels.

Only build/kern/*.metal copies are changed: the extra lab kernel head_matrix.metal
is copied beside the stock kernels (main already has lane_step_wo_conv/gemm_step_wo_conv).
No engine sources are modified.
"""
import pathlib
import shutil
import sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
if out.exists():
    shutil.rmtree(out)
out.mkdir(parents=True)
for f in sorted(src.glob("*.metal")):
    shutil.copy2(f, out / f.name)
head_matrix = pathlib.Path(__file__).resolve().parent / "head_matrix.metal"
if head_matrix.exists():
    shutil.copy2(head_matrix, out / head_matrix.name)
# Stay-alive controller probe kernel is compiled in the stream.metal unit so it
# shares the exact stock mix/norm helper code and compile flags.
stay = pathlib.Path(__file__).resolve().parent / "stay_controller.metal"
if stay.exists():
    with (out / "stream.metal").open("a") as f:
        f.write("\n" + stay.read_text())
