#include <stdio.h>
#include <stdint.h>
int main() {
  puts("start"); fflush(stdout);
  __asm__ volatile("smstart za\n\tsmstop za\n\t" ::: "memory");
  puts("za switch ok"); fflush(stdout);
  __asm__ volatile("smstart za\n\tzero {za}\n\tsmstop za\n\t" ::: "memory");
  puts("zero za ok"); fflush(stdout);
  __asm__ volatile("smstart sm\n\tsmstart za\n\tptrue p0.s\n\tfmov z0.s, #1.0\n\tfmopa za0.s, p0/m, p0/m, z0.s, z0.s\n\tsmstop za\n\tsmstop sm\n\t" ::: "memory");
  puts("fmopa ok"); fflush(stdout);
  return 0;
}
