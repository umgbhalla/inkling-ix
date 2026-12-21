#include <stdio.h>
#include <stdint.h>
#include <pthread.h>
#include <time.h>
#include <stdlib.h>
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9; }
static void sme_block(uint64_t iters) {
  __asm__ volatile(
    "smstart sm\n\tsmstart za\n\t"
    "fmov z0.h, #1.0\n\tfmov z1.h, #0.5\n\tptrue p0.h\n\t"
    "mov x1, %0\n\t"
    "1:\n\t"
    "fmopa za0.s, p0/m, p0/m, z0.h, z1.h\n\t"
    "fmopa za1.s, p0/m, p0/m, z0.h, z1.h\n\t"
    "fmopa za2.s, p0/m, p0/m, z0.h, z1.h\n\t"
    "fmopa za3.s, p0/m, p0/m, z0.h, z1.h\n\t"
    "subs x1, x1, #1\n\t"
    "bne 1b\n\t"
    "smstop za\n\tsmstop sm\n\t"
    : : "r"(iters) : "x1", "z0", "z1", "p0", "memory", "cc");
}
typedef struct { int blocks; } arg_t;
static void *worker(void *vp) {
  arg_t *a = vp;
  for (int i = 0; i < a->blocks; ++i) sme_block(2000000);
  return NULL;
}
int main(int argc, char **argv) {
  int blocks = argc > 1 ? atoi(argv[1]) : 200;
  int nt = argc > 2 ? atoi(argv[2]) : 12;
  pthread_t th[16]; arg_t a = { blocks };
  double t0 = now();
  for (int i = 0; i < nt; ++i) pthread_create(&th[i], NULL, worker, &a);
  for (int i = 0; i < nt; ++i) pthread_join(th[i], NULL);
  double wall = now() - t0;
  double ops = (double)blocks * (double)nt * 2000000.0 * 4.0 * 2048.0;
  printf("sme_load nt=%d blocks=%d wall=%.3fs TFLOPS=%.2f\n", nt, blocks, wall, ops/wall/1e12);
  return 0;
}
