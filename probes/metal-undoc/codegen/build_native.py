#!/usr/bin/env python3
import json, re, subprocess, sys, os, pathlib
root = pathlib.Path(__file__).resolve().parent
src = pathlib.Path(sys.argv[1]).resolve()
entries = sys.argv[2:]
msl = os.environ.get("MSL","4.0")
tag = re.sub(r'[^A-Za-z0-9_.-]','_',src.stem)
air = root/"air"/f"{tag}.air"
mlib = root/"lib"/f"{tag}.metallib"
native = root/"native"/f"{tag}.native"
tt = root/"tt_tmp"/f"{tag}.mtlp-json"
def run(cmd, input=None):
    return subprocess.run(cmd, input=input, capture_output=True, text=True, timeout=30)
r=run(["xcrun","metal",f"-std=metal{msl}","-c",str(src),"-o",str(air)])
if r.returncode: print("METAL_FAIL", tag, r.stderr.strip()[:300]); sys.exit(1)
r=run(["xcrun","metallib",str(air),"-o",str(mlib)])
if r.returncode: print("METALLIB_FAIL", tag, r.stderr.strip()[:300]); sys.exit(1)
if not entries:
    text=src.read_text()
    entries=re.findall(r'kernel\s+void\s+([A-Za-z_]\w*)',text)
    entries=list(dict.fromkeys(entries))
if not entries:
    print("NO_ENTRY", tag); sys.exit(1)
good=entries
payload={"libraries":{"paths":[{"label":"L","path":str(mlib)}]},"pipelines":{"compute_pipelines":[{"compute_function":f"alias:L#{e}"} for e in good]}}
tt.write_text(json.dumps(payload))
r=run([str(pathlib.Path(os.popen("xcrun --find metal-tt").read().strip())),"-macos-version-min","26.5","-arch","applegpu_g16s",str(tt),"-o",str(native)])
if r.returncode or not native.exists():
    print("TT_FAIL", tag, (r.stderr or r.stdout).strip()[:500]); sys.exit(2)
print("OK", tag, "entries="+",".join(good), native.stat().st_size)
