#!/usr/bin/env python3
import sys
N=int(sys.argv[1]); L=int(sys.argv[2]); salt=sys.argv[3]
print("#include <metal_stdlib>\nusing namespace metal;")
for i in range(N):
    lines=[]
    for k in range(L):
        lines.append(f"  a = fma(a, b, c + {k}.0f * 0.0001f + {salt}.{k%97}f);")
    body="\n".join(lines)
    print(f"""
kernel void k{i}(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {{
  float a = float(gid) * 0.0001f + {i}.0f;
  float b = 1.0000001f;
  float c = 0.5f;
{body}
  if (gid < n) out[gid] = a;
}}""")
