"""Exercise the optional GPU clock helper field without GPU work."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path


def test_clock():
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        runner = root / "probes/harness/ixprobe"
        runner.parent.mkdir(parents=True)
        shutil.copy2(Path(__file__).with_name("ixprobe"), runner)

        helper = root / "clock helper"
        helper.write_text(
            '#!/bin/bash\n'
            'ready=$1; stop=$2; out=$3\n'
            ': > "$ready"\n'
            'while [ ! -e "$stop" ]; do sleep 0.02; done\n'
            'printf \'%s\\n\' \'{"v":1,"ms":10,"ph":{"P15":100.0},"cltm":{"NO_CLTM":100.0},"thr":{"total":0,"ivdm":0},"ivdm_max":0}\' > "$out"\n'
        )
        helper.chmod(0o700)
        failing = root / "failing-clock"
        failing.write_text("#!/bin/bash\nexit 3\n")
        failing.chmod(0o700)
        never = root / "never-clock"
        never.write_text("#!/bin/bash\nexec sleep 30\n")
        never.chmod(0o700)

        def run(name, clock=None):
            args = [runner, name, "--repeat", "1", "--max-wait", "0", "--lease", "cpu", "--", "true"]
            env = dict(os.environ, IX_LOAD_MAX="10000", IX_GPU_IDLE_MAX="100", IX_OTHER_CPU_MAX="10000")
            env.pop("IX_GPU_CLOCK", None)
            if clock is not None:
                env["IX_GPU_CLOCK"] = str(clock)
            result = subprocess.run(args, env=env, timeout=20)
            assert result.returncode == 0, result.returncode
            meta = (root / "probes/results/clean" / name / "run-1.meta").read_text()
            assert "clean=1" in meta, meta
            return meta

        meta = run("plain")
        assert "\ngpu_clock=\n" in meta, meta

        meta = run("helper", helper)
        assert '\ngpu_clock={"v":1,"ms":10,"ph":{"P15":100.0},"cltm":{"NO_CLTM":100.0},"thr":{"total":0,"ivdm":0},"ivdm_max":0}\n' in meta, meta

        meta = run("failing", failing)
        assert "\ngpu_clock=\n" in meta, meta

        meta = run("never", never)
        assert "\ngpu_clock=\n" in meta, meta

        assert not (root / "probes/.lease/cpu").exists()
        print("Empty, populated, failing and never-ready helper cases passed.")


if __name__ == "__main__":
    test_clock()
