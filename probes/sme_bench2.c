#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#include <time.h>

static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9; }

#define DEF_FN(name, body) \
static void name(uint64_t iters) { \
  __asm__ volatile( \
    "smstart sm\n\t" \
    "smstart za\n\t" \
    body \
    "smstop za\n\t" \
    "smstop sm\n\t" \
    : : "r"(iters) : "x1", "z0", "z1", "z2", "z3", "p0", "memory", "cc"); \
}

// 1 tile f32: 16x16 MACs = 512 flops per fmopa
DEF_FN(sme_f32_1,
  "fmov z0.s, #1.0\n\t"
  "fmov z1.s, #0.5\n\t"
  "ptrue p0.s\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_f32_4,
  "fmov z0.s, #1.0\n\t"
  "fmov z1.s, #0.5\n\t"
  "ptrue p0.s\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "fmopa za0.s, p0/m, p0/m, z0.s, z1.s\n\t"
  "fmopa za1.s, p0/m, p0/m, z0.s, z1.s\n\t"
  "fmopa za2.s, p0/m, p0/m, z0.s, z1.s\n\t"
  "fmopa za3.s, p0/m, p0/m, z0.s, z1.s\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_f16_4,
  "fmov z0.h, #1.0\n\t"
  "fmov z1.h, #0.5\n\t"
  "ptrue p0.h\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "fmopa za1.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "fmopa za2.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "fmopa za3.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_bf16_4,
  "fmov z0.h, #1.0\n\t"
  "fmov z1.h, #0.5\n\t"
  "ptrue p0.h\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "bfmopa za0.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "bfmopa za1.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "bfmopa za2.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "bfmopa za3.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_s8_4,
  "mov z0.b, #1\n\t"
  "mov z1.b, #2\n\t"
  "ptrue p0.b\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n\t"
  "smopa za1.s, p0/m, p0/m, z0.b, z1.b\n\t"
  "smopa za2.s, p0/m, p0/m, z0.b, z1.b\n\t"
  "smopa za3.s, p0/m, p0/m, z0.b, z1.b\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_f16_1,
  "fmov z0.h, #1.0\n\t"
  "fmov z1.h, #0.5\n\t"
  "ptrue p0.h\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_bf16_1,
  "fmov z0.h, #1.0\n\t"
  "fmov z1.h, #0.5\n\t"
  "ptrue p0.h\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "bfmopa za0.s, p0/m, p0/m, z0.h, z1.h\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

DEF_FN(sme_s8_1,
  "mov z0.b, #1\n\t"
  "mov z1.b, #2\n\t"
  "ptrue p0.b\n\t"
  "mov x1, %0\n\t"
  "1:\n\t"
  "smopa za0.s, p0/m, p0/m, z0.b, z1.b\n\t"
  "subs x1, x1, #1\n\t"
  "bne 1b\n\t")

typedef struct { void (*fn)(uint64_t); uint64_t iters; } arg_t;
static void *worker(void *vp) { arg_t *a = vp; a->fn(a->iters); return NULL; }

static void run(const char *name, void (*fn)(uint64_t), uint64_t iters, double flops_per_iter, int nt) {
  pthread_t th[16]; arg_t args[16];
  double t0 = now();
  for (int i = 0; i < nt; ++i) { args[i].fn = fn; args[i].iters = iters; pthread_create(&th[i], NULL, worker, &args[i]); }
  for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
  double dt = now() - t0;
  double ops = flops_per_iter * (double)iters * nt;
  printf("%-12s threads=%2d time=%.4fs TFLOPS=%.2f\n", name, nt, dt, ops/dt/1e12);
  fflush(stdout);
}

int main() {
  uint64_t it = 50000000;
  run("f32_1tile", sme_f32_1, it, 512.0, 1);
  run("f32_4tile", sme_f32_4, it, 4*512.0, 1);
  run("f16_1tile", sme_f16_1, it, 2048.0, 1);
  run("bf16_1tile", sme_bf16_1, it, 2048.0, 1);
  run("s8_1tile", sme_s8_1, it, 8192.0, 1);
  int nts[] = {1, 2, 4, 6, 8, 12};
  for (int k = 0; k < 6; ++k) {
    int nt = nts[k];
    run("f32_4tile", sme_f32_4, it/2, 4*512.0, nt);
    run("f16_4tile", sme_f16_4, it/2, 4*2048.0, nt);
    run("bf16_4tile", sme_bf16_4, it/2, 4*2048.0, nt);
    run("s8_4tile", sme_s8_4, it/2, 4*8192.0, nt);
  }
  return 0;
}
