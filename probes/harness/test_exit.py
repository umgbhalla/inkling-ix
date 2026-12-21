"""Exercise launch errors and repeated commands without an actual workload."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def test_exit():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        runner = root / "probes/harness/ixprobe"
        runner.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).with_name("ixprobe"), runner)

        def run(name, *command, repeat=1):
            # Keep unrelated machine load out of this private command-status fixture.
            args = [runner, name, "--repeat", str(repeat), "--max-wait", "0", "--lease", "cpu", "--", *command]
            env = dict(os.environ, IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="100", IX_OTHER_CPU_MAX="10000")
            result = subprocess.run(args, env=env, timeout=20)
            assert not (root / "probes/.lease/cpu").exists()
            return result.returncode

        reports = root / "probes/results/clean"
        missing = root / "missing"
        rc = run("missing", missing)
        meta = (reports / "missing/run-1.meta").read_text()
        assert "clean=0" in meta and "exit=127" in meta, meta
        assert rc == 127
        assert str(missing) in (reports / "missing/run-1.out").read_text()
        assert run("empty") == 2

        script = root / "probe with spaces"
        script.write_text('#!/bin/bash\necho "$IX_SCRATCH"\nif [ "$IX_RUN" = 1 ]; then exit 7; fi\n')
        script.chmod(0o600)
        assert run("not-executable", script) == 126
        assert "exit=126" in (reports / "not-executable/run-1.meta").read_text()
        script.chmod(0o700)
        assert run("mixed", script, repeat=2) == 7
        assert "exit=7" in (reports / "mixed/run-1.meta").read_text()
        assert "clean=1" in (reports / "mixed/run-2.meta").read_text()
        for k in (1, 2):
            scratch = (reports / f"mixed/run-{k}.out").read_text().strip()
            assert scratch and not Path(scratch).exists()
        print("Launch errors, literal paths, mixed repeats and cleanup passed.")


if __name__ == "__main__":
    test_exit()
