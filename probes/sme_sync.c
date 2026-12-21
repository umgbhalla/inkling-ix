#include <stdio.h>
#include <stdint.h>
#include <time.h>
static double now(void) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec + ts.tv_nsec*1e-9; }
int main() {
  const uint64_t N = 10000000;
  double t0 = now();
  for (uint64_t i = 0; i < N; ++i) { __asm__ volatile("smstart sm\n\tsmstop sm\n\t" ::: "memory"); }
  double dt = now() - t0;
  printf("smstart_sm+smstop_sm avg_ns=%.2f (N=%llu)\n", dt/N*1e9, (unsigned long long)N);
  t0 = now();
  for (uint64_t i = 0; i < N; ++i) { __asm__ volatile("smstart za\n\tsmstop za\n\t" ::: "memory"); }
  dt = now() - t0;
  printf("smstart_za+smstop_za avg_ns=%.2f\n", dt/N*1e9);
  t0 = now();
  for (uint64_t i = 0; i < N; ++i) { __asm__ volatile("smstart sm\n\tsmstart za\n\tzero {za}\n\tsmstop za\n\tsmstop sm\n\t" ::: "memory"); }
  dt = now() - t0;
  printf("sm+za+zero avg_ns=%.2f\n", dt/N*1e9);
  return 0;
}
