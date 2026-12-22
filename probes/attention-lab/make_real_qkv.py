#!/usr/bin/env python3
"""Write captured real q/K/V vectors from vectors/t1_trace.npz as raw binary.
Format: 26*3072 float32 q (token,head,dim), then 26*1024 uint16 K bf16 bits, then 26*1024 uint16 V bits.
Usage: python3 make_real_qkv.py OUT.bin [vectors/t1_trace.npz]
"""
import sys, struct
import numpy as np
z = np.load(sys.argv[2] if len(sys.argv) > 2 else 'vectors/t1_trace.npz')
q = np.ascontiguousarray(z['00.q'].astype(np.float32))       # (26,24,128)
k = np.ascontiguousarray((z['00.k'].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))  # (26,8,128)
v = np.ascontiguousarray((z['00.v'].astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
with open(sys.argv[1], 'wb') as f:
    f.write(q.tobytes()); f.write(k.tobytes()); f.write(v.tobytes())
print('wrote', sys.argv[1], 26, q.shape, k.shape, v.shape)
