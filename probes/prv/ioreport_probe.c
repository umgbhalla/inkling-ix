// Read-only IOReport enumeration probe.
// Loads /usr/lib/libIOReport.dylib from the dyld shared cache via dlopen and
// calls only channel-copy / subscription / sample APIs. No writes.
// Build: clang -O2 -fblocks -framework CoreFoundation -o ioreport_probe ioreport_probe.c
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <time.h>

typedef CFMutableDictionaryRef (*fn_copy_all)(uint64_t, uint64_t);
typedef CFMutableDictionaryRef (*fn_copy_group)(CFStringRef, CFStringRef, uint64_t, uint64_t);
typedef void *(*fn_create_sub)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
typedef CFDictionaryRef (*fn_create_samples)(void *, CFMutableDictionaryRef, CFTypeRef);
typedef CFDictionaryRef (*fn_create_delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef);
typedef int (*fn_iterate)(CFDictionaryRef, int (^)(CFDictionaryRef));
typedef CFStringRef (*fn_get_str)(CFDictionaryRef);
typedef int64_t (*fn_simple_get)(CFDictionaryRef, int);
typedef int32_t (*fn_get_fmt)(CFDictionaryRef);
typedef int (*fn_get_count)(CFDictionaryRef);

static fn_copy_all p_copy_all;
static fn_copy_group p_copy_group;
static fn_create_sub p_create_sub;
static fn_create_samples p_create_samples;
static fn_create_delta p_create_delta;
static fn_iterate p_iterate;
static fn_get_str p_get_group, p_get_subgroup, p_get_name, p_get_driver, p_get_unitlabel;
typedef int64_t (*fn_get_unit)(CFDictionaryRef);
static fn_get_unit p_get_unit;
static fn_get_fmt p_get_fmt;
static fn_simple_get p_simple_get;
static fn_get_count p_get_count;

static void cfstr_to_buf(CFStringRef s, char *buf, size_t n) {
    buf[0] = 0;
    if (!s) return;
    CFTypeID tid = CFGetTypeID(s);
    if (tid != CFStringGetTypeID()) {
        snprintf(buf, n, "<non-string type=%lu ptr=%p>", (unsigned long)tid, (void *)s);
        return;
    }
    if (!CFStringGetCString(s, buf, n, kCFStringEncodingUTF8)) {
        // fall back to description
        CFStringRef d = CFCopyDescription(s);
        if (d) { CFStringGetCString(d, buf, n, kCFStringEncodingUTF8); CFRelease(d); }
    }
}

int main(void) {
    void *h = dlopen("/usr/lib/libIOReport.dylib", RTLD_LAZY | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    #define LOAD(name, var) var = dlsym(h, name); if (!var) { fprintf(stderr, "missing %s\n", name); return 2; }
    LOAD("IOReportCopyAllChannels", p_copy_all);
    LOAD("IOReportCopyChannelsInGroup", p_copy_group);
    LOAD("IOReportCreateSubscription", p_create_sub);
    LOAD("IOReportCreateSamples", p_create_samples);
    LOAD("IOReportCreateSamplesDelta", p_create_delta);
    LOAD("IOReportIterate", p_iterate);
    LOAD("IOReportChannelGetGroup", p_get_group);
    LOAD("IOReportChannelGetSubGroup", p_get_subgroup);
    LOAD("IOReportChannelGetChannelName", p_get_name);
    LOAD("IOReportChannelGetDriverName", p_get_driver);
    LOAD("IOReportChannelGetUnit", p_get_unit);
    LOAD("IOReportChannelGetUnitLabel", p_get_unitlabel);
    LOAD("IOReportChannelGetFormat", p_get_fmt);
    LOAD("IOReportSimpleGetIntegerValue", p_simple_get);
    LOAD("IOReportGetChannelCount", p_get_count);
    #undef LOAD

    setvbuf(stdout, NULL, _IOLBF, 0);
    printf("IOReport probe on macOS 26.5.2 (25F84)\n");
    printf("libIOReport loaded at %p\n\n", h);

    CFMutableDictionaryRef all = p_copy_all(0, 0);
    if (!all) { fprintf(stderr, "IOReportCopyAllChannels(0,0) returned NULL\n"); return 3; }
    int total = p_get_count(all);
    printf("IOReportCopyAllChannels(0,0): channels=%d\n", total);

    // Collect unique groups while printing every channel.
    static char groups[1024][128];
    __block int ngroups = 0;
    __block int chans = 0;
    printf("\n=== ALL CHANNELS (group | subgroup | driver | channel | unit | unitlabel | format) ===\n");
    p_iterate(all, ^int(CFDictionaryRef ch) {
        char g[128], sg[128], nm[256], drv[128], ulab[128];
        cfstr_to_buf(p_get_group(ch), g, sizeof g);
        cfstr_to_buf(p_get_subgroup(ch), sg, sizeof sg);
        cfstr_to_buf(p_get_name(ch), nm, sizeof nm);
        cfstr_to_buf(p_get_driver(ch), drv, sizeof drv);
        int64_t unit = p_get_unit ? p_get_unit(ch) : 0;
        cfstr_to_buf(p_get_unitlabel(ch), ulab, sizeof ulab);
        int32_t fmt = p_get_fmt ? p_get_fmt(ch) : -1;
        printf("%s | %s | %s | %s | unit=0x%llx (%s) | fmt=%d\n", g, sg, drv, nm, (unsigned long long)unit, ulab, fmt);
        chans++;
        if (g[0]) {
            int found = 0;
            for (int gi = 0; gi < ngroups; gi++) if (strcmp(groups[gi], g) == 0) { found = 1; break; }
            if (!found && ngroups < 1024) snprintf(groups[ngroups++], 128, "%s", g);
        }
        return 0;
    });
    printf("\niterated channels=%d unique_groups=%d\n", chans, ngroups);

    printf("\n=== GROUP SUMMARY (CopyChannelsInGroup) ===\n");
    for (int i = 0; i < ngroups; i++) {
        char g[128]; snprintf(g, sizeof g, "%s", groups[i]);
        CFStringRef gs = CFStringCreateWithCString(NULL, g, kCFStringEncodingUTF8);
        CFMutableDictionaryRef gd = p_copy_group(gs, NULL, 0, 0);
        int n = gd ? p_get_count(gd) : -1;
        printf("group %-32s copy=%p count=%d\n", g, gd, n);
        if (gd) CFRelease(gd);
        CFRelease(gs);
    }

    // Subscription test: try all channels, then each group.
    printf("\n=== SUBSCRIPTION + SAMPLE TEST (no sudo) ===\n");
    CFMutableDictionaryRef subscribed = NULL;
    void *sub = p_create_sub(NULL, all, &subscribed, 0, NULL);
    printf("CreateSubscription(all): sub=%p subscribed=%p\n", sub, subscribed);
    if (sub && subscribed) {
        CFDictionaryRef s0 = p_create_samples(sub, subscribed, NULL);
        printf("CreateSamples#0: %p\n", s0);
        // tiny CPU burn ~60 ms (one thread, light)
        struct timespec t0, t1; clock_gettime(CLOCK_MONOTONIC, &t0);
        volatile double x = 0.0;
        do { for (int k = 0; k < 200000; k++) x += 1.0 / (k + 1.0);
             clock_gettime(CLOCK_MONOTONIC, &t1);
        } while ((t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000 < 250);
        CFDictionaryRef s1 = p_create_samples(sub, subscribed, NULL);
        printf("CreateSamples#1: %p\n", s1);
        if (s0 && s1) {
            CFDictionaryRef delta = p_create_delta(s0, s1, NULL);
            printf("CreateSamplesDelta: %p\n", delta);
            if (delta) {
                __block int dn = 0;
                p_iterate(delta, ^int(CFDictionaryRef ch) {
                    char g[128], nm[128], ulab[128];
                    cfstr_to_buf(p_get_group(ch), g, sizeof g);
                    cfstr_to_buf(p_get_name(ch), nm, sizeof nm);
                    int64_t unit = p_get_unit ? p_get_unit(ch) : 0;
                    cfstr_to_buf(p_get_unitlabel(ch), ulab, sizeof ulab);
                    int32_t fmt = p_get_fmt ? p_get_fmt(ch) : -1;
                    if (fmt == 1) {
                        int64_t v = p_simple_get(ch, 0);
                        if (v != 0 || strncmp(g, "Energy Model", 12) == 0)
                            printf("  delta %-24s %-36s unit=0x%llx(%s) val=%lld\n", g, nm, (unsigned long long)unit, ulab, v);
                    } else if (fmt != 2) {
                        printf("  delta %-24s %-36s unit=0x%llx(%s) fmt=%d\n", g, nm, (unsigned long long)unit, ulab, fmt);
                    }
                    dn++;
                    return 0;
                });
                printf("delta channels=%d\n", dn);
                CFRelease(delta);
            }
        }
        if (s0) CFRelease(s0);
        if (s1) CFRelease(s1);
    }
    if (sub) CFRelease(sub);
    if (subscribed) CFRelease(subscribed);

    // Per-group subscription attempts to see which groups need privilege.
    printf("\n=== PER-GROUP SUBSCRIPTION STATUS ===\n");
    int nsub_ok = 0, nsub_null = 0;
    for (int i = 0; i < ngroups; i++) {
        char g[128]; snprintf(g, sizeof g, "%s", groups[i]);
        CFStringRef gs = CFStringCreateWithCString(NULL, g, kCFStringEncodingUTF8);
        CFMutableDictionaryRef gd = p_copy_group(gs, NULL, 0, 0);
        if (!gd) { printf("group %-32s copy=NULL\n", g); continue; }
        CFMutableDictionaryRef gsub = NULL;
        void *gsubp = p_create_sub(NULL, gd, &gsub, 0, NULL);
        CFDictionaryRef gs0 = NULL, gs1 = NULL;
        if (gsubp && gsub) {
            gs0 = p_create_samples(gsubp, gsub, NULL);
            usleep(50000);
            gs1 = p_create_samples(gsubp, gsub, NULL);
        }
        printf("group %-32s sub=%s samples=%s/%s\n", g,
               gsubp ? "OK" : "NULL", gs0 ? "OK" : "NULL", gs1 ? "OK" : "NULL");
        if (gsubp) nsub_ok++; else nsub_null++;
        if (gs0) CFRelease(gs0);
        if (gs1) CFRelease(gs1);
        if (gsubp) CFRelease(gsubp);
        if (gsub) CFRelease(gsub);
        CFRelease(gd);
        CFRelease(gs);
    }

    printf("\ngroup subscription summary: OK=%d NULL=%d\n", nsub_ok, nsub_null);
    CFRelease(all);
    return 0;
}
