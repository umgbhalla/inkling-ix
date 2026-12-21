// Paired Metal probe for refmath O2 and dense projections. Run via ixprobe.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <chrono>
#include <random>
#include <vector>

extern "C" size_t pack_group(const uint16_t *, size_t, uint32_t *);

using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Clock = std::chrono::steady_clock;
static id<MTLDevice> device;
static id<MTLLibrary> library;
static id<MTLCommandQueue> queue;

static void check(bool ok, NSString *error) {
    if (!ok) {
        NSLog(@"%@", error);
        exit(1);
    }
}

static Buffer allocate(size_t size) {
    Buffer buf = [device newBufferWithLength:size options:MTLResourceStorageModeShared];
    check(buf != nil, @"buffer allocation failed");
    return buf;
}

static Pipeline kernel(NSString *name) {
    NSError *error = nil;
    id<MTLFunction> fn = [library newFunctionWithName:name];
    check(fn != nil, name);
    Pipeline p = [device newComputePipelineStateWithFunction:fn error:&error];
    check(p != nil, error.localizedDescription);
    return p;
}

#include "fixed.h"

struct Matrix {
    FixedBlocks fixed;
    uint32_t rows, cols, blocks;
    Buffer raw, data, bases, x;
    size_t bytes = 0;

    Matrix(uint32_t n, uint32_t k) : rows(n), cols(k), blocks(n * (k / 64)) {
        check(k % 64 == 0 && k && n, @"invalid shape");
        raw = allocate(blocks * 128ul);
        x = allocate(k * 2);
        std::mt19937 rng(42);
        for (uint32_t i = 0; i < k; i++)
            ((uint16_t *)x.contents)[i] = (rng() & 0x807f) | ((119 + rng() % 10) << 7);
    }

    void pack() {
        data = allocate(blocks * 132ul);
        bases = allocate(((blocks + 65535) / 65536) * 8);
        fixed.pack((const uint16_t *)raw.contents, blocks);
        for (uint32_t b = 0; b < blocks; b += 65536) {
            ((uint64_t *)bases.contents)[b >> 16] = bytes;
            auto src = (const uint16_t *)raw.contents + 64 * b;
            auto dst = (uint32_t *)((uint8_t *)data.contents + bytes);
            size_t used = pack_group(src, std::min(blocks - b, 65536u), dst);
            check(used != 0, @"pack failed");
            bytes += used;
        }
    }
};

enum Path { Raw, RawPair, Naive, Window, FixedWidth, Paths };

struct Result {
    double gpu, wall;
};

static void encode(id<MTLComputeCommandEncoder> enc, const Matrix &m, Pipeline p, Buffer out,
                   int repeats, Path path, bool unpack) {
    [enc setComputePipelineState:p];
    uint32_t nb = m.cols / 64;
    if (path == Raw || path == RawPair) {
        [enc setBuffer:m.raw offset:0 atIndex:0];
        [enc setBuffer:m.x offset:0 atIndex:1];
        [enc setBuffer:out offset:0 atIndex:2];
        [enc setBytes:&m.cols length:4 atIndex:3];
    } else {
        [enc setBuffer:(path == FixedWidth ? m.fixed.data : m.data) offset:0 atIndex:0];
        [enc setBuffer:(path == FixedWidth ? m.fixed.exceptions : m.bases) offset:0 atIndex:1];
        if (unpack) {
            [enc setBuffer:out offset:0 atIndex:2];
            [enc setBytes:&m.blocks length:4 atIndex:3];
        } else {
            [enc setBuffer:m.x offset:0 atIndex:2];
            [enc setBuffer:out offset:0 atIndex:3];
            [enc setBytes:&nb length:4 atIndex:4];
            [enc setBytes:&m.blocks length:4 atIndex:5];
        }
    }
    for (int i = 0; i < repeats; i++)
        [enc dispatchThreadgroups:MTLSizeMake(unpack ? m.blocks : m.rows, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(path == Raw || path == Naive ? 64 : 32, 1, 1)];
}

static Result finish(id<MTLCommandBuffer> cmd, id<MTLComputeCommandEncoder> enc, int repeats) {
    [enc endEncoding];
    auto t = Clock::now();
    [cmd commit];
    [cmd waitUntilCompleted];
    double wall = std::chrono::duration<double>(Clock::now() - t).count();
    check(cmd.status == MTLCommandBufferStatusCompleted, cmd.error.localizedDescription);
    return {(cmd.GPUEndTime - cmd.GPUStartTime) * 1e6 / repeats, wall * 1e6 / repeats};
}

static Result run(const Matrix &m, Pipeline p, Buffer out, int repeats,
                  Path path, bool unpack = false) {
    @autoreleasepool {
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        encode(enc, m, p, out, repeats, path, unpack);
        return finish(cmd, enc, repeats);
    }
}

static void codecTest() {
    // All words in order, a widest group, and every width at the tail.
    Matrix m(65536 + 1024 + 9, 64);
    auto w = (uint16_t *)m.raw.contents;
    for (uint32_t i = 0; i < 65536 * 64; i++) w[i] = i % 2 ? 65535 : 0;
    for (uint32_t i = 0; i < 65536; i++) w[65536 * 64 + i] = i;
    for (uint32_t width = 0; width <= 8; width++) {
        unsigned mask = (1u << width) - 1;
        for (int i = 0; i < 64; i++) {
            unsigned delta = i == 63 ? mask : (i * 37) & mask;
            w[(65536 + 1024 + width) * 64 + i] = ((255 - delta) << 7) | (i & 127);
        }
    }
    m.pack();
    Buffer out = allocate(m.raw.length);
    NSArray *decoders = @[@"unpack_bf16", @"unpack_window", @"unpack_fixed"];
    for (int i = Naive; i < Paths; i++) {
        NSString *name = decoders[i - Naive];
        memset(out.contents, 0x5a, out.length);
        run(m, kernel(name), out, 1, Path(i), true);
        check(memcmp(out.contents, m.raw.contents, out.length) == 0, name);
    }
    printf("codec words=%lu widths=0..8 mismatches=0\n", m.raw.length / 2);
}

static float expand(uint16_t bits) {
    uint32_t word = uint32_t(bits) << 16;
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

// Independent scalar check on the small adversarial input (no subnormals).
static void checkCPU(const Matrix &m, Buffer output) {
    auto w = (const uint16_t *)m.raw.contents;
    auto x = (const uint16_t *)m.x.contents;
    for (unsigned row = 0; row < m.rows; row++) {
        float partial[64] = {};
        for (unsigned k = 0; k < m.cols; k++)
            partial[k % 64] += expand(w[row * m.cols + k]) * expand(x[k]);
        float sum = 0;
        for (float part : partial) sum += part;
        check(!memcmp(&sum, (float *)output.contents + row, 4), @"CPU mismatch");
    }
}

static void measure(Matrix &m, const char *name, bool timeIt) {
    m.pack();
    Pipeline paths[] = {kernel(@"gemv_raw_bf16"), kernel(@"gemv_raw_pair"), kernel(@"gemv_code_bf16"), kernel(@"gemv_window"), kernel(@"gemv_fixed")};
    const char *names[] = {"raw", "raw_pair", "naive", "window", "fixed"};
    Buffer y[Paths];
    Result cold[Paths];
    for (int i = 0; i < Paths; i++) {
        y[i] = allocate(m.rows * 4);
        memset(y[i].contents, 0x11 * (i + 1), y[i].length);
        cold[i] = run(m, paths[i], y[i], 1, Path(i));
        check(memcmp(y[0].contents, y[i].contents, y[i].length) == 0, @"cold GEMV bit mismatch");
    }
    printf("%s N=%u K=%u raw=%lu packed=%lu fixed=%lu exceptions=%zu bitMism=0\n", name, m.rows, m.cols,
           m.raw.length, m.bytes + m.bases.length, m.fixed.data.length + m.fixed.exceptions.length,
           m.fixed.exceptionCount);
    if (!timeIt) {
        checkCPU(m, y[0]);
        return;
    }
    std::vector<double> gpu[Paths], wall[Paths];
    int repeats = std::clamp(int(384000000 / m.raw.length), 1, 60);
    for (int round = 0; round < 15; round++) {
        for (int j = 0; j < Paths; j++) {
            int i = (round + j) % Paths;
            auto r = run(m, paths[i], y[i], repeats, Path(i));
            check(memcmp(y[0].contents, y[i].contents, y[i].length) == 0, @"warm GEMV bit mismatch");
            gpu[i].push_back(r.gpu);
            wall[i].push_back(r.wall);
        }
    }
    for (int i = 0; i < Paths; i++) {
        std::sort(gpu[i].begin(), gpu[i].end());
        std::sort(wall[i].begin(), wall[i].end());
        printf("  %s reps=%d cold_gpu_us=%.2f cold_wall_us=%.2f gpu_min=%.2f gpu_p50=%.2f wall_min=%.2f wall_p50=%.2f\n",
               names[i], repeats, cold[i].gpu, cold[i].wall, gpu[i][0], gpu[i][7], wall[i][0], wall[i][7]);
    }
}

static void synthetic(unsigned n, unsigned k) {
    Matrix m(n, k);
    auto w = (uint16_t *)m.raw.contents;
    std::mt19937 rng(7);
    for (uint32_t i = 0; i < m.blocks * 64; i++)
        w[i] = (rng() & 0x807f) | ((115 + rng() % 15) << 7);
    measure(m, "generated", true);
}

static void cancellation() {
    Matrix m(17, 2304);
    auto w = (uint16_t *)m.raw.contents;
    std::mt19937 rng(7);
    for (uint32_t i = 0; i < m.blocks * 64; i++)
        w[i] = (rng() & 0x807f) | ((105 + rng() % 24) << 7);
    // Cancellation in a single lane makes changing the order visible.
    for (uint32_t i = 0; i < m.cols; i++) {
        ((uint16_t *)m.x.contents)[i] = 0x3f80;
        w[i] = 0;
    }
    w[0] = 0x4b80; w[64] = 0x3f80; w[128] = 0xcb80;
    measure(m, "synthetic", false);
}

#include "sweep.h"

int main(int argc, char **argv) {
    @autoreleasepool {
        bool stream = argc == 4 && !strcmp(argv[3], "sweep");
        check(argc == 3 || stream || (argc == 4 && !strcmp(argv[3], "full")),
              @"usage: bench LIBRARY SAFETENSORS [full|sweep]");
        setbuf(stdout, nullptr);
        device = MTLCreateSystemDefaultDevice();
        queue = [device newCommandQueue];
        NSError *error = nil;
        library = [device newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:&error];
        check(library != nil, error.localizedDescription);
        codecTest();
        cancellation();
        NSFileHandle *file = [NSFileHandle fileHandleForReadingAtPath:@(argv[2])];
        check(file != nil, @"missing checkpoint");
        uint64_t len;
        [[file readDataOfLength:8] getBytes:&len length:8];
        NSDictionary *header = [NSJSONSerialization JSONObjectWithData:[file readDataOfLength:len]
                                                               options:0 error:&error];
        check(header != nil, error.localizedDescription);
        if (stream) {
            @autoreleasepool { sweep(file, header, 8 + len, false); }
            @autoreleasepool { sweep(file, header, 8 + len, true); }
            return 0;
        }
        synthetic(2304, 2304);
        synthetic(2304, 1152);
        synthetic(1152, 2304);
        for (NSString *key in @[@"layers.10.attn.wq_du.weight", @"layers.10.attn.wo_ud.weight",
                                @"layers.10.attn.wk_dv.weight", @"layers.10.attn.wr_du.weight",
                                @"unembed.weight"]) {
            @autoreleasepool {
                NSDictionary *t = header[[@"model.llm." stringByAppendingString:key]];
                check([t[@"dtype"] isEqual:@"BF16"], key);
                unsigned n = [t[@"shape"][0] unsignedIntValue];
                unsigned k = [t[@"shape"][1] unsignedIntValue];
                if (argc == 3) n = std::min(n, 16384u);
                Matrix m(n, k);
                [file seekToFileOffset:8 + len + [t[@"data_offsets"][0] unsignedLongLongValue]];
                [[file readDataOfLength:m.raw.length] getBytes:m.raw.contents length:m.raw.length];
                measure(m, key.UTF8String, true);
            }
        }
    }
}
