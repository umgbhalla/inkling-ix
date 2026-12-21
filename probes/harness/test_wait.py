"""Measure acquisition after a real lock handoff, using a private CPU-only fixture."""

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def test_handoff():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        harness = root / "probes/harness"
        shutil.copytree(Path(__file__).parent, harness)
        lease = root / "probes/.lease/cpu"
        lease.mkdir(parents=True)
        (lease / "pid").write_text(str(os.getpid()))
        env = dict(os.environ, IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="100")
        command = [harness / "ixprobe", "handoff", "--lease", "cpu", "--repeat", "1",
                   "--max-wait", "8", "--", sys.executable, "-c", "import time; print(time.monotonic())"]
        with subprocess.Popen(command, env=env) as job:
            # Dropping a different lease must not start the waiting command.
            other = lease.with_name("gpu")
            other.mkdir()
            time.sleep(0.4)
            other.rmdir()
            time.sleep(0.25)
            report = root / "probes/results/clean/handoff/run-1.out"
            assert job.poll() is None and not report.exists()
            released = time.monotonic()
            (lease / "pid").unlink()
            lease.rmdir()
            assert job.wait(timeout=12) == 0
        stamp = report.read_text()
        delay = float(stamp) - released
        print(f"release to child start {delay:.3f} s [M]")
        assert not lease.exists()
        assert 0 <= delay < 3

        # A lease that disappeared before registration must not cost a retry.
        helper = harness / "wait_lease.py"
        subprocess.run([sys.executable, helper, lease, "10"], check=True, timeout=2)

        # An idle-gate failure must not start the command, or sleep past its budget.
        start = time.monotonic()
        command[command.index("--max-wait") + 1] = "1"
        result = subprocess.run(command, env=dict(env, IX_LOAD_MAX="-1"), timeout=5)
        assert result.returncode == 3 and time.monotonic() - start < 3
        assert report.read_text() == stamp

        # Standalone copies without the helper must still respect the holder.
        helper.unlink()
        lease.mkdir()
        (lease / "pid").write_text(str(os.getpid()))
        result = subprocess.run(command, env=env, timeout=4)
        assert result.returncode == 3 and report.read_text() == stamp
        assert (lease / "pid").read_text() == str(os.getpid())
        print("Unrelated release, absent lease, idle gate and fallback passed.")


if __name__ == "__main__":
    test_handoff()
