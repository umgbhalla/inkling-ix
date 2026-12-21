"""Run with IX [MODEL]. Use ixprobe --lease gpu when supplying the model."""
import re
import subprocess
import sys
import tempfile
from pathlib import Path


def check(ix, directory, model=None):
    ids = directory / "input.ids"

    def reject(mode, prompt, count, reason):
        ids.write_text(prompt)
        result = subprocess.run([ix, mode, directory / "missing-model", ids, count],
                                capture_output=True, text=True, timeout=5)
        assert result.returncode == 2 and not result.stdout and reason in result.stderr, result

    missing = subprocess.run([ix, "generate", directory / "missing-model", ids, "1"],
                             capture_output=True, text=True, timeout=5)
    assert missing.returncode == 2 and not missing.stdout and "cannot read" in missing.stderr
    reject("other", "1", "1", "usage")
    for count in ("0", "-2", "x", "3.5", "18446744073709551616"):
        reject("generate", "1", count, "positive integer")
    reject("profile", "1", "0", "positive integer")
    reject("trace", "  \t\n", "trace.bin", "no token ids")
    for token in ("a", "-1", "200058", "201023", "4294967296"):
        reject("features", "1 " + token, "features.bin", "invalid token id")
    reject("generate", "1 2", "524288", "sequence exceeds")
    reject("profile", "1", "524288", "sequence exceeds")
    reject("generate", "1 2", "9223372036854775807", "sequence exceeds")
    print("Invalid CLI inputs were rejected before model load.")
    if model is None:
        return

    # Fill the minimum capacity. A profile needs one more slot than a single pick.
    ids.write_text("371 151451\n" * 32)

    def generate(mode, count):
        out = subprocess.run([ix, mode, model, ids, str(count)], check=True, timeout=15,
                             capture_output=True, text=True)
        assert not re.search(r"\b(nan|inf)\b", out.stderr, re.IGNORECASE), out.stderr
        assert "prompt 64 tokens in " in out.stderr
        if count == 1:
            assert out.stderr.rstrip().endswith("decode 0 tokens"), out.stderr
        else:
            assert "decode 2 tokens:" in out.stderr and "ms GPU per token" in out.stderr
        if mode == "profile":
            assert "ms in stages" in out.stdout
        picks = [int(word) for word in out.stdout.splitlines()[-1].split()]
        assert len(picks) == count and all(0 <= i < 200058 for i in picks)
        return picks

    single = generate("generate", 1)
    assert single == generate("profile", 1) == generate("generate", 3)[:1]
    print("Single pick, profiled pick and multi-token prefix agree with finite timings.")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        check(sys.argv[1], Path(temp), *sys.argv[2:])
