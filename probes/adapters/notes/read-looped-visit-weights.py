import sys, json, struct
# Reads one small public safetensors file. Prints its header and any small tensors.
import numpy as np
from safetensors import safe_open
with safe_open(sys.argv[1], framework="np") as f:
    print("META", json.dumps(f.metadata())[:3000])
    for k in f.keys():
        t = f.get_tensor(k)
        print(k, t.dtype, t.shape)
        if t.size <= 200:
            print(np.round(t.astype(float), 3).tolist())
