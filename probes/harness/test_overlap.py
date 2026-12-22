"""Exercise the sampler with private process snapshots. No model or GPU work."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def test_overlap():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        harness = root / "probes/harness"
        shutil.copytree(Path(__file__).parent, harness)
        env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}",
                   IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="5")
        ps = root / "ps"
        ps.write_text("""#!/bin/sh
owner=$(cat probes/.lease/*/pid)
echo "PID PPID %CPU COMM"
echo "42 1 12.5 /usr/bin/other"
echo "43 1 3.4 /tmp/another/tool"
echo "45 44 4.5 /tmp/my worktree/engine/build/ix"
if [ "$CASE" = nested ] || [ "$CASE" = busy ]; then
  echo "49 48 99.9 /tmp/inner/python"
  echo "48 44 88.8 /tmp/inner/sh"
fi
if [ "$CASE" = orphan ]; then
  echo "50 51 80.1 /tmp/unknown"
fi
echo "44 $owner 3.0 /bin/bash"
echo "$owner 1 3.0 /bin/bash"
if [ "$CASE" = external ] || [ "$CASE" = gpu_busy ]; then
  echo "46 43 1.2 /tmp/the other/engine/build/ix"
fi
if [ "$CASE" = busy ]; then
  echo "47 43 95.2 /usr/bin/busy"
fi
""")
        ps.chmod(0o700)

        ioreg = root / "ioreg"
        ioreg.write_text("""#!/bin/sh
busy=0
if [ "$CASE" = gpu_busy ] && [ -e active ]; then busy=98; fi
echo '"Device Utilization %"='$busy
""")
        ioreg.chmod(0o700)

        def run(case, lease="gpu"):
            args = [harness / "ixprobe", case, "--repeat", "1", "--lease", lease,
                    "--max-wait", "0", "--", "sh", "-c", "touch active; sleep 0.8; unlink active"]
            subprocess.run(args, cwd=root, env=dict(env, CASE=case), check=True, timeout=10)
            out = root / "probes/results/clean" / case
            meta = (out / "run-1.meta").read_text()
            trace = (out / "run-1.trace").read_text()
            assert trace and not (root / "probes/.lease" / lease).exists()
            return meta, trace

        meta, trace = run("external")
        assert "clean=0" in meta and "other_engine=46" in meta, meta
        assert "other_engine=46" in trace and "12.5 /usr/bin/other" in trace
        meta, trace = run("nested")
        assert "clean=1" in meta and "other_engine" not in trace, meta
        assert "12.5 /usr/bin/other" in trace and "inner" not in trace, trace
        meta, trace = run("busy")
        assert "clean=0" in meta and "other_cpu=95.2%" in meta, meta
        assert "95.2 /usr/bin/busy" in trace, trace
        meta, trace = run("orphan")
        assert "clean=0" in meta and "other_cpu=80.1%" in meta, meta
        meta, trace = run("gpu_busy", "cpu")
        assert "clean=0" in meta and "other_engine=46" in meta, meta
        print("External engine, nested engine, busy GPU and CPU gate passed.")


if __name__ == "__main__":
    test_overlap()
