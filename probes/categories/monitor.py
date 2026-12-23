"""One line per second: heat, clocks, power, load. Needs macmon (no sudo). Stops when STOP appears next to OUT.

usage: monitor.py OUT.jsonl
"""
import json
import os
import pathlib
import subprocess
import sys
import time

out = pathlib.Path(sys.argv[1])
stop = out.with_name("STOP")
heat, beat = None, 0.0
JXA = 'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState'
with subprocess.Popen(["macmon", "pipe", "-i", "1000"], stdout=subprocess.PIPE, text=True) as p, out.open("a") as f:
    for line in p.stdout:
        now = time.time()
        if now - beat > 10:
            heat, beat = int(subprocess.run(["osascript", "-l", "JavaScript", "-e", JXA], capture_output=True, text=True).stdout or -1), now
        d = json.loads(line)
        keep = {k: d.get(k) for k in ("cpu_power", "gpu_power", "ram_power", "sys_power", "battery_percent", "cpu_active_ratio", "gpu_active_ratio", "gpu_freq_mhz")}
        keep.update(d["temp"], fans=[x["rpm"] for x in d["fans"]], ram_gb=d["memory"]["ram_usage"] / 2**30, swap_gb=d["memory"]["swap_usage"] / 2**30)
        f.write(json.dumps(dict(at=now, thermal_state=heat, load=os.getloadavg()[0], **keep)) + "\n")
        f.flush()
        if stop.exists():
            p.terminate()
            break
