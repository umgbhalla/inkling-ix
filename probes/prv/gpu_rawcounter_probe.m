// Read-only enumeration of GPURawCounter source groups (no startSampling).
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>
#import <Metal/Metal.h>
#include <stdio.h>

typedef CFArrayRef (*fn_copy_all)(void);
typedef CFArrayRef (*fn_copy_all_err)(NSError **);

int main(void) {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    printf("metal device: %s\n", dev ? [[dev name] UTF8String] : "(nil)");
    void *h = dlopen("/System/Library/PrivateFrameworks/GPURawCounter.framework/GPURawCounter", RTLD_LAZY);
    if (!h) { fprintf(stderr, "dlopen GPURawCounter failed: %s\n", dlerror()); return 1; }
    fn_copy_all copy_all = (fn_copy_all)dlsym(h, "GRCCopyAllCounterSourceGroup");
    fn_copy_all_err copy_all_err = (fn_copy_all_err)dlsym(h, "GRCCopyAllCounterSourceGroupWithError");
    printf("GPURawCounter framework loaded; GRCCopyAllCounterSourceGroup=%p WithError=%p\n", copy_all, copy_all_err);
    NSError *err = nil;
    NSArray *groups = nil;
    if (copy_all_err) groups = (__bridge NSArray *)copy_all_err(&err);
    else if (copy_all) groups = (__bridge NSArray *)copy_all();
    if (!groups) { printf("groups=NULL err=%s\n", err ? [[err description] UTF8String] : "(none)"); return 2; }
    printf("source groups: %lu\n", (unsigned long)[groups count]);
    for (id g in groups) {
        printf("group: %s\n", [[g description] UTF8String]);
        @try {
            id name = [g performSelector:@selector(name)];
            id feats = [g performSelector:@selector(features)];
            printf("  name=%s\n  features=%s\n", name ? [[name description] UTF8String] : "(nil)", feats ? [[feats description] UTF8String] : "(nil)");
            NSArray *sources = [g performSelector:@selector(sourceList)];
            printf("  sources=%lu\n", (unsigned long)[sources count]);
            for (id s in sources) {
                id sname = [s performSelector:@selector(name)];
                id sf = [s performSelector:@selector(features)];
                printf("    source=%s features=%s\n", sname ? [[sname description] UTF8String] : "(nil)", sf ? [[sf description] UTF8String] : "(nil)");
                if ([s respondsToSelector:@selector(availableCounters)]) {
                    id cs = [s performSelector:@selector(availableCounters)];
                    printf("      availableCounters=%lu\n", (unsigned long)[cs count]);
                    for (id c in (NSArray *)cs) printf("        %s\n", [[c description] UTF8String]);
                }
            }
        } @catch (NSException *e) {
            printf("  exception: %s\n", [[e description] UTF8String]);
        }
    }
    return 0;
}
