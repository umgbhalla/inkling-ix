#include <metal_stdlib>
using namespace metal;

kernel void k0(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 0.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 0.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k1(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 1.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 1.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k2(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 2.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 2.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k3(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 3.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 3.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k4(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 4.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 4.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k5(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 5.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 5.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k6(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 6.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 6.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k7(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 7.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 7.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k8(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 8.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 8.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k9(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 9.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 9.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k10(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 10.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 10.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k11(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 11.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 11.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k12(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 12.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 12.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k13(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 13.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 13.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k14(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 14.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 14.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k15(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 15.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 15.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k16(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 16.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 16.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k17(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 17.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 17.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k18(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 18.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 18.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k19(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 19.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 19.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k20(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 20.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 20.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k21(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 21.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 21.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k22(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 22.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 22.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k23(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 23.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 23.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k24(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 24.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 24.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k25(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 25.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 25.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k26(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 26.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 26.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k27(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 27.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 27.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k28(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 28.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 28.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k29(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 29.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 29.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k30(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 30.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 30.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k31(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 31.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 31.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k32(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 32.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 32.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k33(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 33.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 33.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k34(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 34.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 34.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k35(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 35.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 35.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k36(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 36.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 36.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k37(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 37.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 37.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k38(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 38.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 38.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k39(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 39.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 39.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k40(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 40.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 40.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k41(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 41.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 41.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k42(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 42.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 42.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k43(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 43.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 43.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k44(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 44.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 44.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k45(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 45.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 45.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k46(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 46.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 46.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k47(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 47.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 47.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k48(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 48.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 48.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k49(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 49.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 49.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k50(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 50.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 50.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k51(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 51.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 51.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k52(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 52.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 52.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k53(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 53.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 53.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k54(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 54.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 54.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k55(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 55.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 55.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k56(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 56.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 56.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k57(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 57.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 57.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k58(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 58.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 58.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k59(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 59.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 59.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k60(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 60.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 60.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k61(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 61.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 61.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k62(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 62.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 62.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}

kernel void k63(device float* out [[buffer(0)]], constant uint& n [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  float a = float(gid) * 0.9001f + 63.0f;
  float b = 1.0000001f;
  for (uint k = 0; k < 256; ++k) { a = fma(a, b, 63.0f * 0.0001f + float(k) * 0.00001f); }
  if (gid < n) out[gid] = a;
}
