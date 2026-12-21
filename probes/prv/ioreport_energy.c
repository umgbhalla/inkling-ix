// Light IOReport energy sampler: subscribes to Energy Model (no sudo) and prints
// deltas over a short window. Usage: ioreport_energy [duration_ms]
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
#include <string.h>

typedef CFMutableDictionaryRef (*fn_copy_group)(CFStringRef, CFStringRef, uint64_t, uint64_t);
typedef void *(*fn_create_sub)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*fn_create_samples)(void *, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*fn_create_delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int (*fn_iterate)(CFDictionaryRef, int (^)(CFDictionaryRef));
typedef CFStringRef (*fn_get_str)(CFDictionaryRef);
typedef int64_t (*fn_get_unit)(CFDictionaryRef);
typedef int64_t (*fn_simple_get)(CFDictionaryRef, int);
typedef int32_t (*fn_get_fmt)(CFDictionaryRef);

int main(int argc, char **argv) {
    int ms = argc > 1 ? atoi(argv[1]) : 1000;
    void *h = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY);
    if (!h) { fprintf(stderr, "dlopen failed\n"); return 1; }
    fn_copy_group copy_group = dlsym(h, "IOReportCopyChannelsInGroup");
    fn_create_sub create_sub = dlsym(h, "IOReportCreateSubscription");
    fn_create_samples create_samples = dlsym(h, "IOReportCreateSamples");
    fn_create_delta create_delta = dlsym(h, "IOReportCreateSamplesDelta");
    fn_iterate iterate = dlsym(h, "IOReportIterate");
    fn_get_str get_name = dlsym(h, "IOReportChannelGetChannelName");
    fn_get_unit get_unit = dlsym(h, "IOReportChannelGetUnit");
    fn_simple_get simple_get = dlsym(h, "IOReportSimpleGetIntegerValue");
    fn_get_fmt get_fmt = dlsym(h, "IOReportChannelGetFormat");
    CFStringRef group = CFStringCreateWithCString(NULL, "Energy Model", kCFStringEncodingUTF8);
    CFMutableDictionaryRef chans = copy_group(group, NULL, 0, 0);
    if (!chans) { fprintf(stderr, "no Energy Model channels\n"); return 2; }
    CFMutableDictionaryRef subch = NULL;
    void *sub = create_sub(NULL, chans, &subch, 0, NULL);
    if (!sub || !subch) { fprintf(stderr, "subscription failed\n"); return 3; }
    CFDictionaryRef s0 = create_samples(sub, subch, NULL);
    usleep(ms * 1000);
    CFDictionaryRef s1 = create_samples(sub, subch, NULL);
    if (!s0 || !s1) { fprintf(stderr, "samples failed\n"); return 4; }
    CFDictionaryRef delta = create_delta(s0, s1, NULL);
    __block int n = 0;
    iterate(delta, ^int(CFDictionaryRef ch) {
        int32_t fmt = get_fmt(ch);
        if (fmt != 1) return 0;
        int64_t v = simple_get(ch, 0);
        if (v == 0) return 0;
        char nm[128]; CFStringRef ns = get_name(ch);
        nm[0] = 0;
        if (ns) CFStringGetCString(ns, nm, sizeof nm, kCFStringEncodingUTF8);
        int64_t unit = get_unit(ch);
        // only print interesting channels (skip per-core DTL noise)
        if (strstr(nm, "DTL") || strstr(nm, "PACC") || strstr(nm, "EACC")) return 0;
        printf("%-20s unit=0x%llx val=%lld\n", nm, (unsigned long long)unit, v);
        n++;
        return 0;
    });
    printf("sampled %d ms, %d channels printed\n", ms, n);
    return 0;
}
