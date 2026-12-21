#!/usr/bin/env python3
# Generate N compute kernels with identical structure but a salt so two metallibs have distinct code.
import sys
N=int(sys.argv[1]) if len(sys.argv)>1 else 64
salt=sys.argv[2] if len(sys.argv)>2 else "1"
print("#include <metal_stdlib>\nusing namespace metal;")
for i in range(N):
    print(f"""
kernel void k{i}(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {{
  float a = float(gid) * 0.{salt}001f + {i}.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) {{ a = fma(a, b, {i}.0f * 0.0001f + float(k) * 0.00001f); }}
  if (gid < n) out[gid] = a;
}}""")
