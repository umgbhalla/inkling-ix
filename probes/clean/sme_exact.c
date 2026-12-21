// GAP-SME-03: are SME FMOPA (fp32), BFMOPA (bf16->fp32) and FMOPA (f16->fp32) results reproducible by a
// scalar reference with a defined rounding order? Counts element matches against candidate references.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <stdlib.h>
#define N 16
#define K 64
static uint32_t rs = 12345u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static float rndf(void) { float m = (float)(rnd() & 0xFFFFFF) / 16777216.0f + 0.5f; int e = (int)(rnd() % 24) - 12; return ((rnd()&1)?-1:1) * ldexpf(m, e); }
static uint16_t f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16); }
static float bf2f(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

static void fmopa_f32(const float* A, const float* B, float* C) {
  __asm__ volatile(
    "smstart\n zero {za}\n ptrue p0.s\n mov x9, %[A]\n mov x10, %[B]\n mov x11, %[KN]\n"
    "1:\n ld1w {z0.s}, p0/z, [x9]\n ld1w {z1.s}, p0/z, [x10]\n fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n"
    "add x9, x9, #64\n add x10, x10, #64\n subs x11, x11, #1\n b.ne 1b\n"
    "mov w12, #0\n mov x13, %[C]\n"
    "2:\n mova z2.s, p0/m, za0h.s[w12, 0]\n st1w {z2.s}, p0, [x13]\n add x13, x13, #64\n add w12, w12, #1\n cmp w12, #16\n b.ne 2b\n"
    "smstop\n"
    :: [A]"r"(A), [B]"r"(B), [KN]"r"((long)K), [C]"r"(C)
    : "x9","x10","x11","x12","x13","v0","v1","v2","memory","cc");
}
static void bfmopa(const uint16_t* A, const uint16_t* B, float* C) { // A,B: K steps x 32 bf16
  __asm__ volatile(
    "smstart\n zero {za}\n ptrue p0.h\n ptrue p1.s\n mov x9, %[A]\n mov x10, %[B]\n mov x11, %[KN]\n"
    "1:\n ld1h {z0.h}, p0/z, [x9]\n ld1h {z1.h}, p0/z, [x10]\n bfmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
    "add x9, x9, #64\n add x10, x10, #64\n subs x11, x11, #1\n b.ne 1b\n"
    "mov w12, #0\n mov x13, %[C]\n"
    "2:\n mova z2.s, p1/m, za0h.s[w12, 0]\n st1w {z2.s}, p1, [x13]\n add x13, x13, #64\n add w12, w12, #1\n cmp w12, #16\n b.ne 2b\n"
    "smstop\n"
    :: [A]"r"(A), [B]"r"(B), [KN]"r"((long)K), [C]"r"(C)
    : "x9","x10","x11","x12","x13","v0","v1","v2","memory","cc");
}
static void fmopa_f16(const _Float16* A, const _Float16* B, float* C) {
  __asm__ volatile(
    "smstart\n zero {za}\n ptrue p0.h\n ptrue p1.s\n mov x9, %[A]\n mov x10, %[B]\n mov x11, %[KN]\n"
    "1:\n ld1h {z0.h}, p0/z, [x9]\n ld1h {z1.h}, p0/z, [x10]\n fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n"
    "add x9, x9, #64\n add x10, x10, #64\n subs x11, x11, #1\n b.ne 1b\n"
    "mov w12, #0\n mov x13, %[C]\n"
    "2:\n mova z2.s, p1/m, za0h.s[w12, 0]\n st1w {z2.s}, p1, [x13]\n add x13, x13, #64\n add w12, w12, #1\n cmp w12, #16\n b.ne 2b\n"
    "smstop\n"
    :: [A]"r"(A), [B]"r"(B), [KN]"r"((long)K), [C]"r"(C)
    : "x9","x10","x11","x12","x13","v0","v1","v2","memory","cc");
}
static float rto(double d) { // round double to float, round-to-odd
  float t = (float)d; double back = (double)t; if (back == d) return t;
  // truncate toward zero then force LSB to 1
  float z = (fabs(back) > fabs(d)) ? nextafterf(t, 0.0f) : t;
  uint32_t u; memcpy(&u, &z, 4); u |= 1; memcpy(&z, &u, 4); return z;
}
static int same(float a, float b) { uint32_t x, y; memcpy(&x,&a,4); memcpy(&y,&b,4); return x == y; }

int main(void) {
  setvbuf(stdout, NULL, _IONBF, 0);
  static float A[K*N], B[K*N], C[N*N];
  for (int i = 0; i < K*N; i++) { A[i] = rndf(); B[i] = rndf(); }
  fmopa_f32(A, B, C);
  int m_fma = 0, m_mul_add = 0;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
    float f = 0, g = 0;
    for (int k = 0; k < K; k++) { f = fmaf(A[k*N+i], B[k*N+j], f); g = g + A[k*N+i]*B[k*N+j]; }
    m_fma += same(C[i*N+j], f); m_mul_add += same(C[i*N+j], g);
  }
  printf("FMOPA f32 (K=%d, %d elems): match fmaf-chain %d, mul-then-add %d\n", K, N*N, m_fma, m_mul_add);

  static uint16_t Ab[K*32], Bb[K*32]; static float Cb[N*N];
  for (int i = 0; i < K*32; i++) { Ab[i] = f2bf(rndf()); Bb[i] = f2bf(rndf()); }
  bfmopa(Ab, Bb, Cb);
  int r1=0, r2=0, r3=0, r4=0, r5=0, r6=0;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
    float acc1=0, acc2=0, acc3=0, acc4=0, acc5=0, acc6=0;
    for (int k = 0; k < K; k++) {
      float a0=bf2f(Ab[k*32+2*i]), a1=bf2f(Ab[k*32+2*i+1]), b0=bf2f(Bb[k*32+2*j]), b1=bf2f(Bb[k*32+2*j+1]);
      acc5 = acc5 + rto((double)a0*b0 + (double)a1*b1);            // Arm BFDOT-style: pair sum round-to-odd, then RNE add
      acc6 = rto((double)acc6 + rto((double)a0*b0 + (double)a1*b1)); // all round-to-odd
      acc1 = fmaf(a1, b1, fmaf(a0, b0, acc1));                       // two fused steps, even first
      acc2 = fmaf(a0, b0, fmaf(a1, b1, acc2));                       // odd first
      acc3 = (float)((double)acc3 + (double)a0*b0 + (double)a1*b1); // single rounding of exact-ish sum
      acc4 = acc4 + (float)((double)a0*b0 + (double)a1*b1);         // round pair sum, then add
    }
    float c = Cb[i*N+j];
    r1 += same(c, acc1); r2 += same(c, acc2); r3 += same(c, acc3); r4 += same(c, acc4); r5 += same(c, acc5); r6 += same(c, acc6);
  }
  printf("BFMOPA bf16->f32: match fma(even then odd) %d, fma(odd then even) %d, single-round sum %d, round-pair-then-add %d, pair-RTO-then-RNE-add %d, all-RTO %d (of %d)\n", r1, r2, r3, r4, r5, r6, N*N);

  static _Float16 Ah[K*32], Bh[K*32]; static float Ch[N*N];
  for (int i = 0; i < K*32; i++) { Ah[i] = (_Float16)(rndf()*0.01f); Bh[i] = (_Float16)(rndf()*0.01f); }
  fmopa_f16(Ah, Bh, Ch);
  r1=r2=r3=r4=0;
  for (int i = 0; i < N; i++) for (int j = 0; j < N; j++) {
    float acc1=0, acc2=0, acc3=0, acc4=0;
    for (int k = 0; k < K; k++) {
      float a0=Ah[k*32+2*i], a1=Ah[k*32+2*i+1], b0=Bh[k*32+2*j], b1=Bh[k*32+2*j+1];
      acc1 = fmaf(a1, b1, fmaf(a0, b0, acc1)); acc2 = fmaf(a0, b0, fmaf(a1, b1, acc2));
      acc3 = (float)((double)acc3 + (double)a0*b0 + (double)a1*b1); acc4 = acc4 + (float)((double)a0*b0 + (double)a1*b1);
    }
    float c = Ch[i*N+j];
    r1 += same(c, acc1); r2 += same(c, acc2); r3 += same(c, acc3); r4 += same(c, acc4);
  }
  printf("FMOPA f16->f32: match fma(even then odd) %d, fma(odd then even) %d, single-round sum %d, round-pair-then-add %d (of %d)\n", r1, r2, r3, r4, N*N);
  return 0;
}
