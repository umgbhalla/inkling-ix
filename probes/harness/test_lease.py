"""Run the actual ixprobe scripts in a private repo. No model or GPU work."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def git(root, *args):
    subprocess.run(["git", "-C", root, *args], check=True)


def run(tree, lease, *cmd):
    # Only test the lock. A busy workstation must not satisfy the assertion.
    return subprocess.run(
        [tree / "probes/harness/ixprobe", "test", "--repeat", "1", "--lease", lease, "--max-wait", "0", "--", *cmd],
        cwd=tree,
        env=dict(os.environ, IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="100"),
        timeout=15,
    ).returncode


def test_leases():
    with tempfile.TemporaryDirectory() as temp:
        main, linked = Path(temp) / "primary checkout", Path(temp) / "linked checkout"
        harness = main / "probes/harness"
        harness.mkdir(parents=True)
        shutil.copy2(Path(__file__).with_name("ixprobe"), harness)
        git(main, "init", "-q")
        git(main, "add", "probes/harness/ixprobe")
        git(main, "-c", "user.name=ixprobe", "-c", "user.email=test@example.invalid",
            "commit", "--no-gpg-sign", "-qm", "fixture")
        git(main, "worktree", "add", "-q", "--detach", linked)

        for kind in ("cpu", "gpu", "mem"):
            lock = main / "probes/.lease" / kind
            lock.mkdir(parents=True)
            (lock / "pid").write_text(str(os.getpid()))
            assert run(linked, kind, "echo", "unexpected") == 3, f"{kind} ran while held"
            assert (lock / "pid").read_text() == str(os.getpid())
            (lock / "pid").unlink()
            lock.rmdir()

        lock = main / "probes/.lease/mem"
        assert run(linked, "mem", "cat", lock / "pid") == 0
        report = "probes/results/clean/test/run-1.out"
        assert (linked / report).read_text().strip().isdigit(), "runner did not take the primary lock"
        assert not (main / report).exists()
        assert not lock.exists(), "runner did not release the lock"

        # An unrelated checkout and a standalone copy keep their own locks.
        for name in ("independent", "standalone"):
            other = Path(temp) / name
            shutil.copytree(harness, other / "probes/harness")
            if name == "independent":
                git(other, "init", "-q")
            local = other / "probes/.lease/cpu"
            assert run(other, "cpu", "cat", local / "pid") == 0
            assert (other / report).read_text().strip().isdigit()
            assert not local.exists()
        print("Contention, release, report placement and checkout isolation passed.")


if __name__ == "__main__":
    test_leases()
