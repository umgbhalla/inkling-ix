// Read-only Objective-C metadata inventory via dlopen + objc runtime.
// Usage: objcinventory <framework binary path> [name filter]
// Does not call any framework API; only lists class/method/property/ivar names.
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#import <dlfcn.h>
#import <mach-o/dyld.h>
#import <stdio.h>

static int cmpstr(const void *a, const void *b) {
    return strcmp(*(const char **)a, *(const char **)b);
}

static void printMethods(Class cls, BOOL isMeta, FILE *out) {
    unsigned int n = 0;
    Method *ms = class_copyMethodList(isMeta ? object_getClass(cls) : cls, &n);
    const char **names = calloc(n ? n : 1, sizeof(char *));
    for (unsigned int i = 0; i < n; i++) {
        const char *sel = sel_getName(method_getName(ms[i]));
        char *s = NULL;
        asprintf(&s, "%c %s", isMeta ? '+' : '-', sel);
        names[i] = s;
    }
    qsort(names, n, sizeof(char *), cmpstr);
    for (unsigned int i = 0; i < n; i++) fprintf(out, "      %s\n", names[i]);
    for (unsigned int i = 0; i < n; i++) free((void *)names[i]);
    free(names);
    free(ms);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <path> [filter]\n", argv[0]); return 2; }
    const char *path = argv[1];
    const char *filter = argc > 2 ? argv[2] : NULL;
    void *h = dlopen(path, RTLD_LAZY | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen failed: %s\n", dlerror()); return 1; }
    // Find loaded image(s) whose name matches the framework basename.
    const char *base = strrchr(path, '/'); base = base ? base + 1 : path;
    uint32_t nimg = _dyld_image_count();
    Class *all = NULL; unsigned int nall = 0, cap = 0;
    for (uint32_t i = 0; i < nimg; i++) {
        const char *iname = _dyld_get_image_name(i);
        if (!iname) continue;
        const char *ibase = strrchr(iname, '/'); ibase = ibase ? ibase + 1 : iname;
        if (strcmp(ibase, base) != 0) continue;
        unsigned int cnt = 0;
        const char **names = objc_copyClassNamesForImage(iname, &cnt);
        for (unsigned int j = 0; j < cnt; j++) {
            Class c = objc_getClass(names[j]);
            if (!c) continue;
            if (nall == cap) { cap = cap ? cap * 2 : 64; all = realloc(all, cap * sizeof(Class)); }
            all[nall++] = c;
        }
        if (names) free(names);
    }
    if (nall == 0) {
        // Fallback: image name may differ; scan all images containing framework stem.
        fprintf(stderr, "no classes found by basename %s\n", base);
    }
    // Dedup and sort by class name.
    const char **cnames = calloc(nall ? nall : 1, sizeof(char *));
    unsigned int m = 0;
    for (unsigned int i = 0; i < nall; i++) {
        const char *nm = class_getName(all[i]);
        BOOL dup = NO;
        for (unsigned int j = 0; j < m; j++) if (strcmp(cnames[j], nm) == 0) { dup = YES; break; }
        if (!dup) cnames[m++] = nm;
    }
    qsort(cnames, m, sizeof(char *), cmpstr);
    fprintf(stderr, "classes=%u\n", m);
    printf("# Objective-C class inventory: %s\n", path);
    printf("# classes: %u\n\n", m);
    for (unsigned int i = 0; i < m; i++) {
        const char *nm = cnames[i];
        if (filter && !strstr(nm, filter)) continue;
        Class cls = objc_getClass(nm);
        Class meta = object_getClass(cls);
        Class sup = class_getSuperclass(cls);
        printf("class %s : %s\n", nm, sup ? class_getName(sup) : "(root)");
        unsigned int pn = 0;
        objc_property_t *ps = class_copyPropertyList(cls, &pn);
        for (unsigned int k = 0; k < pn; k++) {
            printf("    @property %s  [%s]\n", property_getName(ps[k]),
                   property_getAttributes(ps[k]) ? property_getAttributes(ps[k]) : "");
        }
        free(ps);
        unsigned int ivn = 0;
        Ivar *ivs = class_copyIvarList(cls, &ivn);
        for (unsigned int k = 0; k < ivn; k++) {
            printf("    ivar %s %s\n", ivar_getName(ivs[k]),
                   ivar_getTypeEncoding(ivs[k]) ? ivar_getTypeEncoding(ivs[k]) : "");
        }
        free(ivs);
        printf("    methods (+):\n"); printMethods(cls, YES, stdout);
        printf("    methods (-):\n"); printMethods(cls, NO, stdout);
        unsigned int pcn = 0;
        Protocol * __unsafe_unretained *pcs = class_copyProtocolList(cls, &pcn);
        for (unsigned int k = 0; k < pcn; k++)
            printf("    protocol %s\n", protocol_getName(pcs[k]));
        free(pcs);
        printf("\n");
    }
    return 0;
}
