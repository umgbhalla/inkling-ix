// Read-only queries of _ANEDeviceInfo class methods (no daemon connection, no model).
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>

int main(void) {
    @autoreleasepool {
        setbuf(stdout, NULL);
        void *h = dlopen("/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine", RTLD_LAZY);
        if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
        Class cls = objc_getClass("_ANEDeviceInfo");
        if (!cls) { fprintf(stderr, "_ANEDeviceInfo not found\n"); return 2; }
        printf("_ANEDeviceInfo class=%p\n", cls);
        NSArray *sels = @[
            @"hasANE", @"numANEs", @"numANECores", @"aneArchitectureType", @"aneBoardType",
            @"aneSubType", @"aneSubTypeAndVariant", @"aneSubTypeProductVariant", @"aneSubTypeVariant",
            @"productName", @"buildVersion", @"isInternalBuild", @"isVirtualMachine",
            @"isExcessivePowerDrainWhenIdle", @"precompiledModelChecksDisabled"
        ];
        for (NSString *s in sels) {
            SEL sel = NSSelectorFromString(s);
            if (![cls respondsToSelector:sel]) { printf("%-30s (not implemented)\n", [s UTF8String]); continue; }
            NSMethodSignature *sig = [cls methodSignatureForSelector:sel];
            const char *rt = [sig methodReturnType];
            NSInvocation *inv = [NSInvocation invocationWithMethodSignature:sig];
            inv.target = cls;
            inv.selector = sel;
            [inv invoke];
            if (rt[0] == '@') {
                __unsafe_unretained id r = nil;
                [inv getReturnValue:&r];
                printf("%-30s = %s (enc=%s)\n", [s UTF8String], r ? [[r description] UTF8String] : "(nil)", rt);
            } else if (rt[0] == 'B') {
                BOOL r = 0; [inv getReturnValue:&r];
                printf("%-30s = %s (enc=%s)\n", [s UTF8String], r ? "YES" : "NO", rt);
            } else if (rt[0] == 'q' || rt[0] == 'Q' || rt[0] == 'l' || rt[0] == 'L' || rt[0] == 'i' || rt[0] == 'I') {
                unsigned long long r = 0; [inv getReturnValue:&r];
                printf("%-30s = %llu (enc=%s)\n", [s UTF8String], r, rt);
            } else {
                printf("%-30s (unsupported return enc=%s)\n", [s UTF8String], rt);
            }
        }
    }
    return 0;
}
