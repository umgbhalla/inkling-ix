"""Supervise one short ixprobe child using public macOS power and thermal state."""
import ctypes as c
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def thermal_reader():
    c.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
    objc = c.CDLL("/usr/lib/libobjc.A.dylib")
    ptr = c.c_void_p
    objc.objc_getClass.argtypes = [c.c_char_p]
    objc.objc_getClass.restype = ptr
    objc.sel_registerName.argtypes = [c.c_char_p]
    objc.sel_registerName.restype = ptr
    get = c.CFUNCTYPE(ptr, ptr, ptr)(("objc_msgSend", objc))
    read = c.CFUNCTYPE(c.c_long, ptr, ptr)(("objc_msgSend", objc))
    process = get(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
    selector = objc.sel_registerName(b"thermalState")
    if not (process and selector):
        raise RuntimeError("thermal state unavailable")
    return lambda: int(read(process, selector))


def ready(*, wait=False):
    ac = "AC Power" in subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    quiet = subprocess.check_output(["sysctl", "-n", "kern.memorystatus_vm_pressure_level"], text=True).strip() == "1"
    if not ac or not quiet:
        raise RuntimeError("need AC power and no memory pressure")
    heat = thermal_reader()
    if wait and heat() != 0:
        print("Cooling before lease", flush=True)
        start = time.monotonic()
        while heat() != 0 and time.monotonic() - start < 600:
            time.sleep(10)
        ready()
    elif heat() != 0:
        raise RuntimeError("non-nominal heat")


def supervise(log, command):
    if not os.getenv("IX_SCRATCH") or os.getenv("IX_RUN") != "1":
        raise RuntimeError("use ixprobe")
    ready()
    heat = thermal_reader()
    start = last = time.monotonic()
    proc = subprocess.Popen(command, start_new_session=True)

    def stopped(*_):
        raise RuntimeError("interrupted")

    signal.signal(signal.SIGTERM, stopped)
    signal.signal(signal.SIGINT, stopped)
    try:
        with log.open("x") as file:
            while True:
                now = time.monotonic()
                state = heat()
                print(round(now-start, 3), state, 0, file=file, flush=True)
                if state != 0:
                    raise RuntimeError("non-nominal heat")
                if proc.poll() is not None:
                    ready()
                    return proc.returncode
                if now - last > 2:
                    ready()
                    last = now
                try:
                    proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()


if __name__ == "__main__":
    sys.exit(supervise(Path(sys.argv[1]), sys.argv[2:]))
