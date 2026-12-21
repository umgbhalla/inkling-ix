"""Check grouped leases against the real runner in a temporary checkout."""
import os
import signal
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def test_sets():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        harness = root / "probes/harness"
        shutil.copytree(Path(__file__).parent, harness)
        locks = root / "probes/.lease"
        locks.mkdir()
        env = dict(os.environ, IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="100")
        runner = harness / "ixprobe"
        owner = str(os.getpid())

        def command(labels, wait="0"):
            return [runner, "group", "--repeat", "1", "--lease", labels, "--max-wait", wait, "--"]

        def run(labels, *cmd):
            job = subprocess.run(command(labels) + list(cmd), cwd=root, env=env, timeout=10)
            return job.returncode

        def hold(label):
            (locks / label).mkdir()
            (locks / label / "pid").write_text(owner)

        def release(label):
            assert (locks / label / "pid").read_text() == owner
            (locks / label / "pid").unlink()
            (locks / label).rmdir()

        # Do not keep earlier claims if any requested resource is busy.
        for busy in ["mem", "gpu", "cpu"]:
            hold(busy)
            assert run("gpu,mem,cpu", "true") == 3
            assert list(locks.iterdir()) == [locks / busy]
            release(busy)

        # The blocking label changes while waiting. The child must see all leases.
        report = root / "probes/results/clean/group/run-1.out"
        hold("mem")
        check = """import os, time
from pathlib import Path
print(time.monotonic())
for label in ("gpu", "mem", "cpu"):
    print((Path("probes/.lease") / label / "pid").read_text().strip())
"""
        args = command("mem,cpu,gpu,mem", "10") + [sys.executable, "-c", check]
        with subprocess.Popen(args, cwd=root, env=env) as job:
            time.sleep(0.5)
            assert not report.exists() and list(locks.iterdir()) == [locks / "mem"]
            hold("gpu")
            release("mem")
            time.sleep(0.5)
            assert not report.exists() and list(locks.iterdir()) == [locks / "gpu"]
            start = time.monotonic()
            release("gpu")
            assert job.wait(timeout=12) == 0
        timestamp, *holders = report.read_text().splitlines()
        assert holders == [str(job.pid)] * 3 and not list(locks.iterdir())
        delay = float(timestamp) - start
        assert 0 <= delay < 3
        print(f"Final release to child start {delay:.3f} s [M]")

        assert run("gpu,mem", "sh", "-c", "exit 7") == 7
        assert not list(locks.iterdir())
        for invalid in ("", "gpu,", ",mem", "cpu,,mem", "gpu,unknown"):
            assert run(invalid, "true") == 2
        assert not list(locks.iterdir())
        # Requests in opposite orders must serialize, including after a stale holder.
        with subprocess.Popen(["true"]) as old:
            old.wait()
        (locks / "mem").mkdir()
        (locks / "mem/pid").write_text(str(old.pid))

        def start(name, labels, script):
            args = command(labels, "8") + ["sh", "-ec", script]
            args[1] = name
            return subprocess.Popen(args, cwd=root, env=env)

        step = "mkdir running; echo enter >> log; sleep 0.5; echo exit >> log; rmdir running"
        with start("first", "mem,gpu", step) as first, start("second", "gpu,mem", step) as second:
            assert first.wait(timeout=12) == second.wait(timeout=12) == 0
        assert (root / "log").read_text().splitlines() == ["enter", "exit"] * 2
        assert not list(locks.iterdir())

        with start("signal", "cpu,gpu,mem", "touch started; sleep 0.8") as job:
            deadline = time.monotonic() + 4
            while not (root / "started").exists():
                assert time.monotonic() < deadline and job.poll() is None
                time.sleep(0.02)
            assert {p.name for p in locks.iterdir()} == {"cpu", "gpu", "mem"}
            job.terminate()
            assert job.wait(timeout=5) == 128 + signal.SIGTERM
        assert not list(locks.iterdir())
        print("Grouped handoff, rollback, stale recovery, contention and interruption passed.")


if __name__ == "__main__":
    test_sets()
