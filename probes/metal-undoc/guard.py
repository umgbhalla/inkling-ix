#!/usr/bin/env python3
"""Run a child command with hard timeout + process-group kill; report exit/signal.
Usage: guard.py <timeout_s> <cmd> [args...]
Never runs privileged operations; intended as a crash/hang guard for GPU probes."""
import os, sys, signal, subprocess, time, json

def main():
    if len(sys.argv) < 3:
        print("usage: guard.py <timeout_s> <cmd> [args...]"); return 2
    timeout = float(sys.argv[1]); cmd = sys.argv[2:]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True, text=True)
    timed_out = False
    try:
        out, _ = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        try: os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        try: out, _ = p.communicate(timeout=2)
        except Exception: out = ""
    dt = time.time() - t0
    rc = p.returncode
    sig = -rc if (rc is not None and rc < 0) else 0
    print(out.rstrip())
    print(json.dumps({"cmd": cmd, "wall_s": round(dt,3), "returncode": rc, "signal": sig, "timed_out": timed_out, "ok": (rc == 0 and not timed_out)}))
    return 0 if (rc == 0 and not timed_out) else 1

if __name__ == "__main__":
    sys.exit(main())
